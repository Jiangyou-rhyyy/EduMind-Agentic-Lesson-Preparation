"""Offline, single-turn GRPO on the independent fact Verifier."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np

from edumind.phase2_agent import QwenGenerator
from edumind.records import rows, write_json, write_rows
from edumind.verifier import CANDIDATE, PROMPT
from edumind.verifier_reward import group_advantages, score_group, validate_gold


def load_cases(directory, resources):
    data, ids, parents, drafts = {}, set(), {}, {}
    for split in ("train", "validation"):
        data[split] = rows(directory / f"{split}.jsonl")
        if not data[split]:
            raise ValueError(f"Empty {split} set")
        for row in data[split]:
            if row["split"] != split or row["id"] in ids or not row["sources"]:
                raise ValueError("Duplicate ID, missing evidence or wrong split")
            ids.add(row["id"])
            validate_gold(row["gold"])
            draft = json.dumps(row["candidate"], sort_keys=True)
            if drafts.setdefault(draft, split) != split:
                raise ValueError("Shared candidate across splits")
            for doc in row["sources"]:
                source = resources[doc["resource_id"]]
                parent = source["parent_resource_id"]
                if source["split"] != split or parents.setdefault(parent, split) != split:
                    raise ValueError("Shared or misplaced textbook source")
                if not doc["text"].strip() or doc["text"] not in source["text"]:
                    raise ValueError("Evidence is missing from the textbook")
    return data


def messages_for(case):
    parts = [{"type": "text", "text": case["request"]}]
    for doc in case["sources"]:
        parts.append({"type": "text", "text": "Source: " + json.dumps(doc, ensure_ascii=False)})
    parts.append({"type": "text", "text": CANDIDATE + json.dumps(case["candidate"], ensure_ascii=False)})
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": parts}]


def sample_group(generator, case, encode, settings, sample_turn):
    prompt = messages_for(case)
    turns = [sample_turn(generator, prompt, settings["max_new_tokens"], settings["clip"])
             for _ in range(settings["group_size"])]
    reports = [turn["raw"] for turn in turns]
    scores = score_group(case["gold"], reports, encode)
    advantages, z = group_advantages(scores, settings["weights"])
    record = {"id": case["id"], "reports": reports, "scores": scores,
              "z_split": z[:, 0].tolist(), "z_verify": z[:, 1].tolist(), "advantages": advantages.tolist()}
    return [{"turns": [turn]} for turn in turns], advantages, record


def evaluate(generator, cases, encode, path):
    results = []
    for case in cases:
        raw = generator(messages_for(case)).text
        score, = score_group(case["gold"], [raw], encode)
        results.append({"id": case["id"], "raw": raw, **score})
    write_rows(path, results)
    return {"lessons": len(results), "valid": sum(r["predicted"] > 0 for r in results),
            **{k: mean(r[k] for r in results) for k in ("split", "verify")}}


def train(generator, params, encode, data, manifest, output):
    import torch
    from edumind.phase2_retrieval import file_sha256
    from grpo_training import append, digest_params, sample_turn, update

    settings = manifest["settings"]
    model = generator.model
    optimizer = torch.optim.AdamW(params, lr=settings["lr"])
    planner_hash = digest_params(model, "planning")
    initial_hash = digest_params(model, "default")
    schedule = list(data["train"])
    random.Random(settings["seed"]).shuffle(schedule)
    step = skipped = 0
    best_step, best_score = 0, -float("inf")

    def validate():
        nonlocal best_step, best_score
        if digest_params(model, "planning") != planner_hash:
            raise RuntimeError("Frozen Planner changed")
        folder = output / f"step-{step:04d}"
        folder.mkdir()
        if step:
            adapter = folder / "adapter"
            model.save_pretrained(adapter, selected_adapters=["default"], safe_serialization=True)
            write_json(folder / "metadata.json", {**manifest, "step": step,
                       "policy_sha256": file_sha256(adapter / "adapter_model.safetensors")})
        metrics = evaluate(generator, data["validation"], encode, folder / "validation.jsonl")
        score = sum(settings["weights"][k] * metrics[k] for k in ("split", "verify"))
        if score > best_score:
            best_step, best_score = step, score
        append(output / "validation.jsonl", {"step": step, "score": score, **metrics})

    validate()
    for group, case in enumerate(schedule[:settings["max_sampled_groups"]], 1):
        episodes, advantages, record = sample_group(generator, case, encode, settings, sample_turn)
        active = bool(np.abs(advantages).max() > 1e-8)
        append(output / "groups.jsonl", {"group": group, "step": step, "active": active, **record})
        if not active:
            skipped += 1
            del episodes
            continue
        for _ in range(min(settings["updates_per_group"], settings["max_policy_updates"] - step)):
            if {id(p) for p in params} != {id(p) for p in model.parameters() if p.requires_grad}:
                raise RuntimeError("Unexpected trainable parameters")
            report = update(generator, episodes, torch.as_tensor(advantages, dtype=torch.float32),
                            optimizer, settings, params)
            step += 1
            append(output / "updates.jsonl", {"group": group, "step": step, **report})
            if step % settings["eval_updates"] == 0:
                validate()
        del episodes
        if step >= settings["max_policy_updates"]:
            break
    if step % settings["eval_updates"]:
        validate()
    if step and digest_params(model, "default") == initial_hash:
        raise RuntimeError("Verifier parameters did not change")
    result = {"updates": step, "skipped_groups": skipped, "best_step": best_step, "best_score": best_score,
              "best_adapter": f"step-{best_step:04d}/adapter" if best_step else None}
    write_json(output / "training.json", result)
    if not step:
        raise RuntimeError("No informative groups. Inspect groups.jsonl before training further.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/phase5_verifier.json"))
    args = parser.parse_args()
    settings = json.loads(args.config.read_bytes())
    if args.output.exists():
        parser.error("Choose a new output directory")
    if settings["group_size"] < 2 or any(settings[k] < 1 for k in (
            "max_new_tokens", "max_policy_updates", "max_sampled_groups", "updates_per_group", "eval_updates")):
        parser.error("Use positive budgets and at least two reports per group")

    from edumind.phase2_retrieval import file_sha256
    from phase4_context import load_project_context, model_path
    from transformers import set_seed
    from verifier_policy import attach, planning_adapter

    set_seed(settings["seed"])
    base, lora, _, resources, search, index = load_project_context(args.storage)
    encode = search.encode
    encode.embedder.model.requires_grad_(False).eval()
    data = load_cases(args.data, resources)
    spec = base["models"]["G0"]
    path = model_path(args.storage, spec)
    if file_sha256(path / "model.safetensors") != spec["weight_sha256"]:
        raise ValueError("Unexpected backbone weights")
    sft = planning_adapter(args.storage)
    generator = QwenGenerator(path, max_new_tokens=settings["max_new_tokens"])
    params = attach(generator, sft, lora)
    manifest = {"role": "verifier", "settings": settings, "base_sha256": spec["weight_sha256"],
                "planning_sha256": file_sha256(sft / "adapter_model.safetensors"),
                "index_sha256": index["index_sha256"], "lora": {k: lora[k] for k in ("r", "alpha", "dropout")},
                "tasks": {split: file_sha256(args.data / f"{split}.jsonl") for split in data}}
    args.output.mkdir(parents=True)
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(train(generator, params, encode, data, manifest, args.output)))


if __name__ == "__main__":
    main()
