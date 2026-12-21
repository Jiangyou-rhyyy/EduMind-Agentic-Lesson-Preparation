"""Train the Qwen embedding adapter with explicit, query-local InfoNCE candidates."""

from collections import Counter
from itertools import islice
import random
import re
from statistics import mean
from time import perf_counter

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

from .phase2_retrieval import LABELS, resource_payload
from .phase3_mining import query_payload


ATTENTION_PROJECTIONS = re.compile(r"model\.language_model\.layers\.\d+\.self_attn\.[qkvo]_proj")


def build_adapter(encoder, config):
    base = encoder.embedder.model
    targets = [name for name, module in base.named_modules()
               if isinstance(module, torch.nn.Linear) and ATTENTION_PROJECTIONS.fullmatch(name)]
    if len(targets) != 4 * base.config.text_config.num_hidden_layers:
        raise ValueError(f"Unexpected Qwen language attention structure: {targets}")
    if config["gradient_checkpointing"]:
        base.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config.use_cache = False
    base.config.text_config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
        target_modules=targets, bias="none", inference_mode=False,
    ))
    model.config.use_cache = False
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not trainable or any(".lora_A." not in name and ".lora_B." not in name for name in trainable):
        raise RuntimeError("Unexpected trainable parameters: only LoRA matrices may be trainable")
    encoder.embedder.max_length = config["max_sequence_length"]
    return model, trainable, targets


def embeddings(embedder, model, payloads):
    conversations = [embedder.format_model_input(**item) for item in payloads]
    inputs = embedder._preprocess_inputs(conversations).to(model.device)
    if any("video" in item for item in payloads) and "pixel_values_videos" not in inputs:
        raise RuntimeError("Expected video pixel tensors in a training batch")
    if any("image" in item for item in payloads) and "pixel_values" not in inputs:
        raise RuntimeError("Expected image pixel tensors in a training batch")
    # Call the underlying model directly. The official public forward disables autograd.
    hidden = model(**inputs, use_cache=False).last_hidden_state
    pooled = embedder._pooling_last(hidden, inputs["attention_mask"])
    return F.normalize(pooled.float(), dim=-1)


def info_nce(query, candidates, positive_count, temperature):
    if not 0 < positive_count < len(candidates) or temperature <= 0:
        raise ValueError("InfoNCE requires positives, negatives, and a positive temperature")
    logits = (candidates @ query.squeeze(0)) / temperature
    return torch.logsumexp(logits, dim=0) - torch.logsumexp(logits[:positive_count], dim=0)


def group_loss(embedder, model, dataset, resources, row, temperature):
    targets = [resource_payload(dataset, resources[identifier]) for field in LABELS for identifier in row[field]]
    query = query_payload(dataset, row)
    query_visual = "image" if "image" in query else "text"
    target_visual = "image" if "image" in targets[0] else "video" if "video" in targets[0] else "text"
    if query_visual == target_visual:
        vectors = embeddings(embedder, model, [query, *targets])
        anchor, candidates = vectors[:1], vectors[1:]
    else:
        anchor = embeddings(embedder, model, [query])
        candidates = embeddings(embedder, model, targets)
    return info_nce(anchor, candidates, len(row["positives"]), temperature)


def smoke_queries(rows, group_count, seed):
    by_direction = {}
    for row in rows:
        by_direction.setdefault((row["query_modality"], row["target_modality"]), []).append(row)
    balanced = [row for group in by_direction.values() for row in group[:2]]
    if not any(row["target_modality"] == "video" for row in balanced):
        raise ValueError("The smoke dataset must contain a valid video target")
    used = {row["query_id"] for row in balanced}
    remaining = [row for row in rows if row["query_id"] not in used]
    random.Random(seed).shuffle(remaining)
    selected = (balanced + remaining)[:group_count]
    if len(selected) < group_count:
        raise ValueError("Insufficient training groups for the configured smoke steps")
    return selected


@torch.inference_mode()
def validation_loss(embedder, model, dataset, resources, rows, temperature):
    model.eval()
    return mean(float(group_loss(embedder, model, dataset, resources, row, temperature)) for row in rows)


def train(encoder, model, trainable, dataset, resources, train_rows, val_rows, config, log, *, smoke):
    seed = config["seed"]
    accumulation = config["gradient_accumulation_steps"]
    temperature = config["temperature"]
    embedder = encoder.embedder
    optimizer = torch.optim.AdamW(trainable.values(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    initial = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
    frozen_versions = {name: param._version for name, param in model.named_parameters() if not param.requires_grad}
    direction = Counter()
    candidates = Counter()
    losses, durations, epochs, live_bytes = [], [], [], []
    gradient_min = float("inf")
    validation_before = None if smoke else validation_loss(embedder, model, dataset, resources, val_rows, temperature)
    if validation_before is not None and not torch.isfinite(torch.tensor(validation_before)):
        raise RuntimeError("Non-finite validation loss before training")
    torch.cuda.reset_peak_memory_stats()
    overall_start = perf_counter()
    for epoch in range(1 if smoke else config["epochs"]):
        if smoke:
            order = smoke_queries(train_rows, config["smoke_optimizer_steps"] * accumulation, seed)
        else:
            order = list(train_rows)
            random.Random(seed + epoch).shuffle(order)
        iterator = iter(order)
        model.train()
        model.visual.eval()
        epoch_losses = []
        while rows := list(islice(iterator, accumulation)):
            started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            detached = []
            for row in rows:
                loss = group_loss(embedder, model, dataset, resources, row, temperature)
                (loss / len(rows)).backward()
                detached.append(loss.detach())
                candidates.update({field: len(row[field]) for field in LABELS})
                direction[f"{row['query_modality']}-to-{row['target_modality']}"] += 1
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True))
            step_loss = float(torch.stack(detached).mean())
            if not torch.isfinite(torch.tensor(step_loss)):
                raise RuntimeError("Non-finite InfoNCE loss")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            elapsed = perf_counter() - started
            gradient_min = min(gradient_min, grad_norm)
            durations.append(elapsed)
            epoch_losses.extend(float(value) for value in torch.stack(detached).cpu())
            losses.append(step_loss)
            live_bytes.append(torch.cuda.memory_allocated())
            event = {"step": len(losses), "epoch": epoch + 1, "loss": step_loss, "gradient_norm": grad_norm,
                     "seconds": elapsed, "allocated_bytes": live_bytes[-1], "groups": len(rows)}
            log(event)
            if smoke or len(losses) % 10 == 0:
                print(f"Step {len(losses)} epoch {epoch + 1}: loss {step_loss:.5f}, "
                      f"grad {grad_norm:.5f}, {elapsed:.2f}s", flush=True)
        epoch_seconds = sum(durations[-((len(order) + accumulation - 1) // accumulation):])
        val_loss = None if smoke else validation_loss(embedder, model, dataset, resources, val_rows, temperature)
        if val_loss is not None and not torch.isfinite(torch.tensor(val_loss)):
            raise RuntimeError("Non-finite validation loss after training")
        epochs.append({"epoch": epoch + 1, "train_loss": mean(epoch_losses), "validation_loss": val_loss,
                       "samples": len(order), "training_step_seconds": epoch_seconds})
        print(f"Epoch {epoch + 1}: train loss {mean(epoch_losses):.5f}, validation {val_loss}", flush=True)
    changed = sum(not torch.equal(initial[name], param.detach().cpu()) for name, param in trainable.items())
    frozen_verified = all(not param.requires_grad and param.grad is None and param._version == frozen_versions[name]
                          for name, param in model.named_parameters() if name in frozen_versions)
    if not changed or not frozen_verified or gradient_min <= 0:
        raise RuntimeError("The update audit did not confirm finite nonzero LoRA-only training")
    return {
        "optimizer_steps": len(losses), "epochs": epochs, "validation_before": validation_before,
        "first_step_loss": losses[0], "last_step_loss": losses[-1], "minimum_gradient_norm": gradient_min,
        "changed_lora_tensors": changed, "frozen_parameters_verified": frozen_verified,
        "group_count_by_direction": dict(direction), "candidate_counts": dict(candidates),
        "mean_step_seconds": mean(durations), "wall_seconds": perf_counter() - overall_start,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "first_step_live_bytes": live_bytes[0], "last_step_live_bytes": live_bytes[-1],
        "tail_live_bytes": live_bytes[-5:],
    }


def load_adapter(encoder, directory):
    encoder.embedder.model = PeftModel.from_pretrained(encoder.embedder.model, directory, is_trainable=False)
    encoder.embedder.model.eval()
    return encoder
