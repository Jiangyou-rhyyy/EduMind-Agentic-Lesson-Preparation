"""Matched CE and dependency-aware LoRA training on native Qwen tool transcripts."""

import argparse
from collections import Counter
import hashlib
import json
import math
from functools import partial
from pathlib import Path
import random
from time import perf_counter

from filelock import FileLock
from peft import LoraConfig, get_peft_model
import torch
from torch.nn import functional as F
from transformers import set_seed

from build_planning_data import PlanningTools
from edumind.records import rows, write_json, write_rows
from edumind.graph_store import connect
from training_rollout import policy_draft
from edumind.phase2_agent import QwenGenerator
from edumind.phase2_retrieval import file_sha256
from edumind.planning import END, decision_masks, plan_text
from evaluate_planning import evaluate
from phase4_context import load_project_context, model_path
from train_phase4_sft import NativeExamples


def verify_decision_tokens(tokenizer, row, tokens, supervised):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    choices, masks = decision_masks(row)
    code_ids = [encode(choice) for choice in choices]
    if any(len(ids) != 1 for ids in code_ids) or len({ids[0] for ids in code_ids}) != len(choices):
        raise ValueError(f"The task does not have distinct single-token codes: {row['id']}")
    reference = [*row["reference"], END]
    header, *body, tail = plan_text(row["reference"]).splitlines()
    suffix = tail + "\n<tool_call>\n"
    standalone = encode("\n".join([header, *body, suffix]))
    first = supervised[0]
    supervised_positions = {index: position for position, index in enumerate(supervised)}
    decision_rows = []
    for step, original_code in enumerate(reference):
        changed_at = None
        for code, [candidate_id] in zip(choices, code_ids, strict=True):
            if code == original_code:
                continue
            changed = body.copy()
            changed[step] = code
            alternative = encode("\n".join([header, *changed, suffix]))
            offsets = [i for i, (a, b) in enumerate(zip(standalone, alternative)) if a != b]
            if len(alternative) != len(standalone) or len(offsets) != 1 or alternative[offsets[0]] != candidate_id:
                raise ValueError(f"Contextual code changes tokenization: {row['id']}, step {step}, code {code}")
            if changed_at is not None and changed_at != offsets[0]:
                raise ValueError("Alternative decisions disagree on their contextual token offset")
            changed_at = offsets[0]
        if changed_at is None or standalone[changed_at] != code_ids[choices.index(original_code)][0]:
            raise ValueError(f"Reference code is not represented by one decision token: {row['id']}")
        if tokens[first:first + changed_at + 1] != standalone[:changed_at + 1]:
            raise ValueError(f"Native assistant plan prefix fails contextual token alignment: {row['id']}, step {step}")
        decision_rows.append(supervised_positions[first + changed_at])
    return torch.tensor(decision_rows), torch.tensor([ids[0] for ids in code_ids]), torch.tensor(masks, dtype=torch.bool)


def dependency_mass_loss(logits, legal):
    """Candidate denominator stays unmasked; only the legal-set numerator is masked."""
    if not legal.any(dim=1).all():
        raise ValueError("An invalid dependency mask has no legal candidate")
    logits = logits.float()
    return torch.logsumexp(logits, dim=-1) - torch.logsumexp(logits.masked_fill(~legal, -torch.inf), dim=-1)


def prepare(rows_to_pack, generator, settings, dataset):
    native = NativeExamples(generator, settings, dataset)
    packed = []
    skipped = []
    for row in rows_to_pack:
        example = native(row)
        if example is None:
            skipped.append(row["id"])
            continue
        batch, active, length, _ = example
        decision = verify_decision_tokens(generator.processor.tokenizer, row, batch["input_ids"][0].tolist(), active.tolist())
        packed.append((row, batch, active, length, decision))
    if not packed:
        raise ValueError("No planning examples fit the sequence budget")
    stats = {"retained": len(packed), "overflow": skipped, "max_length": max(entry[3] for entry in packed),
             "assistant_tokens": sum(len(entry[2]) for entry in packed),
             "decision_tokens": sum(len(entry[4][0]) for entry in packed),
             "nontrivial_legal_sets": sum((entry[4][2].sum(dim=1) > 1).sum().item() for entry in packed),
             "by_group": dict(Counter(entry[0]["task"] for entry in packed))}
    return packed, stats


def losses(model, example, device):
    _, inputs, active, _, decisions = example
    active = active.to(device)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    steps, candidates, legal = (value.to(device) for value in decisions)
    scores = model(**inputs, logits_to_keep=active - 1, use_cache=False).logits[0]
    ce = F.cross_entropy(scores.float(), inputs["input_ids"][0, active], reduction="sum")
    dependency = dependency_mass_loss(scores[steps][:, candidates], legal).sum()
    return ce, dependency


def init_lora(generator, settings):
    original = generator.model
    targets = [name for name, module in original.named_modules() if isinstance(module, torch.nn.Linear)
               and ".language_model.layers." in name and ".self_attn." in name
               and name.rsplit(".", 1)[-1] in {"q_proj", "k_proj", "v_proj", "o_proj"}]
    if len(targets) != 4 * original.config.text_config.num_hidden_layers:
        raise ValueError("The language-only LoRA projections differ from the frozen Qwen snapshot")
    original.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vision = original.model.visual
    generator.model = get_peft_model(original, LoraConfig(r=settings["r"], lora_alpha=settings["alpha"],
                                                          lora_dropout=settings["dropout"], target_modules=targets, bias="none"))
    return vision


def batches(examples, accumulation, max_steps, seed):
    rng = random.Random(seed)
    cohort = list(examples)
    schedule = []
    while len(schedule) < max_steps:
        rng.shuffle(cohort)
        schedule.extend(cohort[offset:offset + accumulation] for offset in range(0, len(cohort), accumulation))
    return schedule[:max_steps]


@torch.inference_mode()
def reference_validation(model, packed, device):
    model.eval()
    ce, dep = 0.0, 0.0
    for example in packed:
        raw_ce, raw_dep = losses(model, example, device)
        ce += raw_ce.item()
        dep += raw_dep.item()
    return {"validation_ce": ce / sum(len(item[2]) for item in packed),
            "validation_dependency": dep / sum(len(item[4][0]) for item in packed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("smoke", "base", "ours"), required=True)
    args = parser.parse_args()
    with FileLock(args.output / f"{args.variant}.lock"):
        record_path = args.output / args.variant / "metrics.json"
        if args.variant != "smoke" and record_path.is_file():
            record = json.loads(record_path.read_bytes())
            adapter = args.output / args.variant / "adapter/adapter_model.safetensors"
            if (record["variant"] != args.variant or file_sha256(adapter) != record["adapter_sha256"]
                    or file_sha256(args.output / "planning_train.jsonl") != record["train_sha256"]
                    or json.loads(Path("configs/phase4_planning.json").read_bytes()) != record["settings"]):
                raise ValueError("Completed planning experiment is incompatible with the current inputs")
            print(f"Verified completed {args.variant} adapter; reusing it", flush=True)
            return
        fit(args)


def fit(args):
    base, settings, dataset, resources, search, manifest = load_project_context(args.storage)
    path = model_path(args.storage, base["models"]["G0"])
    if file_sha256(path / "model.safetensors") != base["models"]["G0"]["weight_sha256"]:
        raise ValueError("Unexpected Qwen generator base weights")
    smoke = args.variant == "smoke"
    datafile = args.output / ("planning_pilot.jsonl" if smoke else "planning_train.jsonl")
    training_rows = rows(datafile)
    dev_rows = [] if smoke else rows(args.output / "planning_validation.jsonl")
    destination = args.output / args.variant
    destination.mkdir(exist_ok=True)
    set_seed(settings["seed"])
    generator = QwenGenerator(path, max_new_tokens=settings["max_new_tokens"])
    split = "train" if smoke else "validation"
    with connect() as graph:
        graph.check_catalog(base["expected_resources_sha256"])
        permitted = graph.planning_ids(split)
    tool = PlanningTools(dataset, resources, search, split, permitted)
    draft = partial(policy_draft, generator=generator, tool=tool, max_tool_calls=settings["max_tool_calls"],
                    max_rounds=settings["max_tool_rounds"])
    training, preprocessing = prepare(training_rows, generator, settings, dataset)
    dev, dev_preprocessing = prepare(dev_rows, generator, settings, dataset) if dev_rows else ([], None)
    print(json.dumps({"training_preprocessing": preprocessing, "validation_preprocessing": dev_preprocessing}), flush=True)
    vision = init_lora(generator, settings)
    model = generator.model
    params = {key: value for key, value in model.named_parameters() if value.requires_grad}
    if not params or any(".lora_" not in key for key in params):
        raise ValueError("Trainable parameters must all be the frozen-backbone LoRA projections")
    initial = {key: value.detach().cpu().clone() for key, value in params.items()}
    initial_sha = hashlib.sha256(b"".join(tensor.numpy().tobytes() for tensor in initial.values())).hexdigest()
    optimizer = torch.optim.AdamW(params.values(), lr=settings["lr"])
    limit = settings["smoke_steps"] if smoke else settings["max_steps"]
    schedule = batches(training, settings["accumulation"], limit, settings["seed"])
    order_sha = hashlib.sha256(json.dumps([[item[0]["id"] for item in group] for group in schedule]).encode()).hexdigest()
    coefficient = 0.0 if args.variant == "base" else settings["lambda_dep"]
    generator.reset_peak_memory()
    started = perf_counter()
    best, best_step, patience_reference, stale = -math.inf, None, -math.inf, 0
    history, validation = [], []
    stop = "max_steps"
    dependency_gradient_l1 = None
    for step, group in enumerate(schedule, 1):
        model.train()
        vision.eval()
        optimizer.zero_grad(set_to_none=True)
        assistant_token_count = sum(len(item[2]) for item in group)
        decision_count = sum(len(item[4][0]) for item in group)
        ce_value, dep_value = 0.0, 0.0
        for index, example in enumerate(group):
            ce, dep = losses(model, example, generator.device)
            if smoke and step == 1 and index == 0:
                gradients = torch.autograd.grad(dep, list(params.values()), retain_graph=True, allow_unused=True)
                dependency_gradient_l1 = sum(grad.abs().sum().item() for grad in gradients if grad is not None)
                if not math.isfinite(dependency_gradient_l1) or dependency_gradient_l1 <= 0.0:
                    raise FloatingPointError("Dependency-only gradients are absent or nonfinite")
            objective = ce / assistant_token_count + coefficient * dep / decision_count
            objective.backward()
            ce_value += ce.detach().item() / assistant_token_count
            dep_value += dep.detach().item() / decision_count
        gradient = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True).item()
        if not all(math.isfinite(value) for value in (ce_value, dep_value, gradient)) or gradient <= 0:
            raise FloatingPointError(f"Invalid training update at step {step}")
        optimizer.step()
        log = {"step": step, "ce": ce_value, "dependency_loss": dep_value, "loss": ce_value + coefficient * dep_value,
               "gradient": gradient, "assistant_tokens": assistant_token_count, "decision_tokens": decision_count,
               "elapsed_seconds": perf_counter() - started}
        history.append(log)
        if smoke or step % 10 == 0:
            print(json.dumps(log), flush=True)
        if not smoke and (step % settings["eval_steps"] == 0 or step == limit):
            ref_metrics = reference_validation(model, dev, generator.device)
            planning_metrics, predictions = evaluate(dev_rows, dataset, draft, training=True)
            if planning_metrics["stop"].get("inference_error", 0) == len(dev_rows):
                raise RuntimeError("Every validation episode encountered an inference error")
            record = {"step": step, **ref_metrics, **planning_metrics}
            validation.append(record)
            print(json.dumps(record), flush=True)
            score = record["validation_selection_score"]
            if score > best:
                best, best_step = score, step
                model.save_pretrained(destination / "adapter", safe_serialization=True)
                write_rows(destination / "best_validation_predictions.jsonl", predictions)
            if score >= patience_reference + settings["min_delta"]:
                patience_reference, stale = score, 0
            else:
                stale += 1
            if stale >= settings["patience"]:
                stop = "validation_plateau"
                break
    changed = sum(not torch.equal(value.detach().cpu(), initial[name]) for name, value in params.items())
    if not changed:
        raise RuntimeError("LoRA weights did not change during planning training")
    result = {"variant": args.variant, "coefficient": coefficient, "settings": settings, "steps": step,
              "stop": stop, "training_preprocessing": preprocessing, "validation_preprocessing": dev_preprocessing,
              "dependency_only_gradient_l1": dependency_gradient_l1, "changed_lora_tensors": changed,
              "trainable_parameters": sum(param.numel() for param in params.values()), "gpu": generator.gpu_metrics(),
              "elapsed_seconds": perf_counter() - started, "initial_lora_sha256": initial_sha,
              "max_budget_data_order_sha256": order_sha, "train_sha256": file_sha256(datafile),
              "index_sha256": manifest["index_sha256"], "best_step": best_step, "validation": validation}
    if smoke:
        model.eval()
        representative = next((row for row in training_rows if row["visual_id"]), training_rows[0])
        probe, predictions = evaluate([representative], dataset, draft, training=True)
        if probe["stop"].get("inference_error"):
            raise RuntimeError("Smoke generation encountered an inference error")
        write_rows(destination / "smoke_predictions.jsonl", predictions)
        result["smoke_generation"] = probe
    else:
        result["adapter_sha256"] = file_sha256(destination / "adapter/adapter_model.safetensors")
    write_rows(destination / "steps.jsonl", history)
    write_json(destination / "metrics.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
