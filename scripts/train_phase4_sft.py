"""Train the Qwen3-VL generator with native chat and assistant-only labels."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from torch.nn import functional as F
from transformers import set_seed

from edumind.phase2_agent import QwenGenerator, TOOL_SPECS, _call_candidates, _final_answer
from edumind.phase2_retrieval import file_sha256, read_jsonl
from edumind.phase4_sft import assistant_mask, transform_media
from phase4_context import inputs, model_path
from training_io import write_json


class NativeExamples:
    def __init__(self, generator, settings, dataset):
        self.generator = generator
        self.settings = settings
        self.dataset = dataset
        self.processor = generator.processor
        tokenizer = self.processor.tokenizer
        self.tokens = dict(start_token=tokenizer.convert_tokens_to_ids("<|im_start|>"),
                           end_token=tokenizer.convert_tokens_to_ids("<|im_end|>"),
                           assistant_header=tokenizer.encode("assistant\n", add_special_tokens=False))
        if len({self.tokens["start_token"], self.tokens["end_token"], tokenizer.unk_token_id}) != 3:
            raise ValueError("Missing Qwen conversation delimiters")

    def __call__(self, row):
        messages = transform_media(row["messages"], self.dataset, resolve=True)
        for message in messages:
            if isinstance(message["content"], list):
                for part in message["content"]:
                    if part["type"] in {"image", "video"}:
                        part["max_pixels"] = self.settings[f"{part['type']}_max_pixels"]
                    if part["type"] == "video":
                        part["min_pixels"] = self.settings["video_min_pixels"]
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, tools=TOOL_SPECS if row["uses_tools"] else None,
        )
        images, video_inputs, video_kwargs = self.generator.process_vision_info(
            messages, image_patch_size=self.processor.image_processor.patch_size,
            return_video_kwargs=True, return_video_metadata=True,
        )
        videos, metadata = (list(values) for values in zip(*video_inputs)) if video_inputs else (None, None)
        batch = self.processor(text=[rendered], images=images, videos=videos, video_metadata=metadata,
                               do_resize=False, padding=False, return_tensors="pt", **video_kwargs)
        ids = batch.input_ids[0].tolist()
        if len(ids) > self.settings["max_length"]:
            return None
        turns = sum(message["role"] == "assistant" for message in messages)
        try:
            labels = assistant_mask(ids, turns=turns, **self.tokens)
        except ValueError as error:
            raise ValueError(f"{row['id']}: {error}") from error
        active = [position for position, token in enumerate(labels) if token != -100]
        vis_ids = {self.processor.tokenizer.convert_tokens_to_ids(token) for token in
                   ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")}
        if not active or active[0] == 0 or any(ids[position] in vis_ids for position in active):
            raise ValueError(f"Invalid supervision in {row['id']}")
        return (dict(batch), torch.tensor(active, dtype=torch.long), len(ids), turns)


def pack(rows, encoder, group):
    prepared = []
    accepted, skipped, tokens, turns = Counter(), Counter(), 0, 0
    for row in rows:
        encoded = encoder(row)
        if encoded is None:
            skipped[row["task"]] += 1
            continue
        prepared.append((row, encoded))
        accepted[row["task"]] += 1
        tokens += len(encoded[1])
        turns += encoded[3]
    stats = {"retained": dict(accepted), "over_context": dict(skipped), "assistant_tokens": tokens,
             "assistant_turns": turns, "max_actual_length": max(item[1][2] for item in prepared)}
    print(json.dumps({"preprocessed": group, **stats}), flush=True)
    return prepared, stats


def smoke_rows(rows, count, rng):
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    for examples in by_task.values():
        rng.shuffle(examples)
    representatives = [row for examples in by_task.values() for row in examples[:4]]
    remainder = [row for examples in by_task.values() for row in examples[4:]]
    rng.shuffle(remainder)
    return [*representatives, *remainder[:count - len(representatives) + 40]]


def loss_sum(model, example, device):
    batch, active, _, _ = example
    active = active.to(device)
    batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    targets = batch["input_ids"][0, active]
    logits = model(**batch, logits_to_keep=active - 1, use_cache=False).logits[0]
    return F.cross_entropy(logits.float(), targets, reduction="sum")


@torch.inference_mode()
def evaluate_loss(model, prepared, device):
    model.eval()
    tokens = sum(len(example[1]) for _, example in prepared)
    return sum(loss_sum(model, example, device).item() for _, example in prepared) / tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("smoke", "formal"))
    args = parser.parse_args()
    base, settings, dataset, _ = inputs(args.storage)
    path = model_path(args.storage, base["models"]["G0"])
    base_hash = file_sha256(path / "model.safetensors")
    if base_hash != base["models"]["G0"]["weight_sha256"]:
        raise ValueError("Unexpected G0 weights")
    audit = json.loads((args.output / "sft_data_audit.json").read_bytes())
    for name, expected in audit["files"].items():
        if file_sha256(args.output / name) != expected:
            raise ValueError(f"SFT data hash mismatch for {name}")
    set_seed(settings["seed"])
    rng = random.Random(settings["seed"])
    out = args.output / args.mode
    out.mkdir(exist_ok=True)
    g = QwenGenerator(path)
    prepare = NativeExamples(g, settings, dataset)
    train_rows = read_jsonl(args.output / "sft_train.jsonl")
    dev_rows = read_jsonl(args.output / "sft_validation.jsonl")
    accumulation = settings["accumulation"]
    smoke = args.mode == "smoke"
    if smoke:
        train_rows = smoke_rows(train_rows, settings["smoke_steps"] * accumulation, rng)
        dev_rows = dev_rows[:16]
    prepared, train_stats = pack(train_rows, prepare, "train")
    dev, dev_stats = pack(dev_rows, prepare, "validation")
    if smoke:
        prepared = prepared[:settings["smoke_steps"] * accumulation]
        if len(prepared) != settings["smoke_steps"] * accumulation:
            raise ValueError("Not enough valid examples for smoke training")

    projections = {"q_proj", "k_proj", "v_proj", "o_proj"}
    targets = [name for name, module in g.model.named_modules() if isinstance(module, torch.nn.Linear)
               and ".language_model.layers." in name and ".self_attn." in name
               and name.rsplit(".", 1)[-1] in projections]
    if len(targets) != 4 * g.model.config.text_config.num_hidden_layers:
        raise ValueError(f"Unexpected language-only LoRA target count: {len(targets)}")
    g.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    g.model.config.use_cache = False
    g.model.config.text_config.use_cache = False
    vision = g.model.model.visual
    model = get_peft_model(g.model, LoraConfig(r=settings["r"], lora_alpha=settings["alpha"],
                                               lora_dropout=settings["dropout"], target_modules=targets, bias="none"))
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not trainable or any(".lora_" not in name for name in trainable):
        raise ValueError("Only LoRA projection parameters may be trainable")
    initial = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=settings["lr"])
    g.reset_peak_memory()
    started = time.perf_counter()
    initial_validation = evaluate_loss(model, dev, g.device)
    if not math.isfinite(initial_validation):
        raise FloatingPointError("Non-finite initial validation CE")
    print(json.dumps({"initial_validation_loss": initial_validation}), flush=True)
    best_loss, best_epoch, step = math.inf, None, 0
    epoch_logs = []
    step_logs = []
    supervised_examples = Counter()
    for epoch in range(1, (1 if smoke else settings["epochs"]) + 1):
        if not smoke:
            rng.shuffle(prepared)
        model.train()
        vision.eval()
        loss_total, token_total = 0.0, 0
        for offset in range(0, len(prepared), accumulation):
            group = prepared[offset:offset + accumulation]
            optimizer.zero_grad(set_to_none=True)
            normalizer = sum(len(example[1]) for _, example in group)
            totals = []
            for row, example in group:
                loss = loss_sum(model, example, g.device)
                (loss / normalizer).backward()
                totals.append(loss.detach())
                supervised_examples[row["task"]] += 1
            total = torch.stack(totals).sum().item()
            grad = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True).item()
            if not math.isfinite(total) or not math.isfinite(grad) or grad == 0:
                raise FloatingPointError(f"Non-finite or inactive update at optimizer step {step + 1}")
            optimizer.step()
            step += 1
            loss_total += total
            token_total += normalizer
            log = {"step": step, "epoch": epoch, "loss": total / normalizer, "grad_norm": grad,
                   "supervised_tokens": normalizer, "elapsed_seconds": time.perf_counter() - started}
            step_logs.append(log)
            if step % (1 if smoke else 10) == 0:
                print(json.dumps(log), flush=True)
        validation = evaluate_loss(model, dev, g.device)
        if not math.isfinite(validation):
            raise FloatingPointError("Non-finite validation CE")
        epoch_log = {"epoch": epoch, "step": step, "loss": loss_total / token_total, "validation_loss": validation}
        epoch_logs.append(epoch_log)
        print(json.dumps(epoch_log), flush=True)
        if validation < best_loss:
            best_loss, best_epoch = validation, epoch
            if not smoke:
                model.save_pretrained(out / "adapter", safe_serialization=True)

    changed = sum(not torch.equal(parameter.detach().cpu(), initial[name]) for name, parameter in trainable.items())
    if changed != len(trainable):
        raise ValueError(f"Only {changed}/{len(trainable)} LoRA weight tensors updated")
    result = {"mode": args.mode, "config": settings, "base_weight_sha256": base_hash, "optimizer": "AdamW",
              "peak_gpu": g.gpu_metrics(), "trainable_parameters": sum(p.numel() for p in trainable.values()),
              "all_parameters": sum(p.numel() for p in model.parameters()), "target_projections": len(targets),
              "changed_lora_tensors": changed, "steps": step, "best_epoch": best_epoch, "epochs": epoch_logs,
              "initial_validation_loss": initial_validation, "train_preprocessing": train_stats,
              "validation_preprocessing": dev_stats, "trained_samples_by_task": dict(supervised_examples),
              "elapsed_seconds": time.perf_counter() - started}
    if smoke:
        g.model = model.eval()
        g.max_new_tokens = 96
        generations = {}
        for row in read_jsonl(args.output / "sft_tool_probe.jsonl"):
            item = row["item"]
            task = item["task"]
            if task not in {"calculate", "slide_qa", "video_qa"} or task in generations:
                continue
            messages = transform_media(row["messages"], dataset, resolve=True)
            tool = "expected_tools" in item
            response = g(messages, tools=TOOL_SPECS if tool else None)
            if not response.text.strip():
                raise ValueError(f"Empty smoke generation for {task}")
            generations[task] = {**vars(response), "native_tool_blocks": len(_call_candidates(response.text)),
                                 "final_json_valid": _final_answer(response.text, item["options"], agent=tool)[2] is None}
        if set(generations) != {"calculate", "slide_qa", "video_qa"}:
            raise ValueError("Incomplete multimodal generation smoke coverage")
        result["generations"] = generations
    else:
        adapter_file = out / "adapter/adapter_model.safetensors"
        set_peft_model_state_dict(model, load_file(adapter_file))
        restored_loss = evaluate_loss(model, dev, g.device)
        if not math.isclose(restored_loss, best_loss, rel_tol=1e-5):
            raise ValueError("Validation CE failed the best-adapter reload check")
        result.update(best_adapter_sha256=file_sha256(adapter_file), restored_validation_loss=restored_loss)
    (out / "steps.jsonl").write_text("".join(json.dumps(log) + "\n" for log in step_logs), encoding="utf-8")
    write_json(out / "training_metrics.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
