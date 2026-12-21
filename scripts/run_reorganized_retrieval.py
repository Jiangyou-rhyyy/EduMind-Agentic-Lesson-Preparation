"""Run one standard LoRA baseline on the new grouped four-modality retrieval dataset."""

import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
import random
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from edumind.phase2_retrieval import (
    LABELS, METRICS, FlatRetriever, QwenEncoder, file_sha256, get_index, ranking_metrics, resource_payload,
)
from edumind.phase3_embedding import build_adapter, embeddings, info_nce, load_adapter
from edumind.phase3_mining import checked_rows
from edumind.reorganized_retrieval import DIRECTIONS, SPLITS, macro_recall5, payload_for_query, validate_groups
from training_io import read, save_checkpoint, write_json


def contrastive_loss(encoder, model, source, resources, row, temperature):
    query = payload_for_query(source, row, resources)
    targets = [resource_payload(source, resources[identifier]) for field in LABELS for identifier in row[field]]
    query_vision = {key for key in query if key != "text"}
    target_vision = {key for key in targets[0] if key != "text"}
    if query_vision == target_vision:
        values = embeddings(encoder.embedder, model, [query, *targets])
        anchor, candidates = values[:1], values[1:]
    else:
        anchor = embeddings(encoder.embedder, model, [query])
        candidates = embeddings(encoder.embedder, model, targets)
    return info_nce(anchor, candidates, len(row["positives"]), temperature)


def average(rows):
    return {"count": len(rows), **{
        key: mean(row["metrics"][key] for row in rows) if rows else None for key in METRICS
    }}


def retrieve(encoder, source, resources, rows, split, label, model_spec, output, history):
    started = perf_counter()
    encoder.embedder.model.eval()
    target_modes = {row["target_modality"] for row in rows}
    candidates = {key: row for key, row in resources.items() if row["split"] == split and row["modality"] in target_modes}
    by_direction = defaultdict(list)
    independent_anchors = []
    strict_subset = []
    fresh_only_pool = []
    predictions = []
    fresh_targets = {target: all(not history[key]["used_for_training_or_scored_evaluation"]
                                 for key, row in candidates.items() if row["modality"] == target) for target in target_modes}
    with TemporaryDirectory(dir=output, prefix="retrieval-") as scratch:
        index, manifest, reused = get_index(source, Path(scratch), candidates, model_spec, encoder, 8, name=label)
        if reused or index.ntotal != len(candidates):
            raise RuntimeError("Every evaluation must rebuild all eligible candidate vectors")
        retriever = FlatRetriever(candidates, index, encoder)
        for row in rows:
            query = payload_for_query(source, row, resources)
            hits = retriever.rank(encoder([query]), modality=row["target_modality"], split=split,
                                  exclude_id=row.get("query_resource_id"))
            ranking = [hit["resource_id"] for hit in hits]
            if not set(row["positives"]).issubset(ranking):
                raise RuntimeError(f"Missing evaluated positives: {row['query_id']}")
            metrics = ranking_metrics(ranking, row["positives"])
            prediction = {"query_id": row["query_id"], "query_modality": row["query_modality"],
                          "target_modality": row["target_modality"], "metrics": metrics, "candidate_count": len(ranking),
                          "top10": ranking[:10], "positives": row["positives"]}
            predictions.append(prediction)
            by_direction[row["query_modality"], row["target_modality"]].append(prediction)
            if not any(history[key]["used_for_training_or_scored_evaluation"]
                       for key in (row["query_provenance_id"], *row["positives"])):
                independent_anchors.append(prediction)
                fresh_ranking = [key for key in ranking if not history[key]["used_for_training_or_scored_evaluation"]]
                fresh_only_pool.append({**prediction, "metrics": ranking_metrics(fresh_ranking, row["positives"]),
                                        "candidate_count": len(fresh_ranking)})
                if fresh_targets[row["target_modality"]]:
                    strict_subset.append(prediction)
    result = {"overall": average(predictions), "by_direction": {
        f"{query}-to-{target}": average(by_direction[query, target]) for query, target in DIRECTIONS
    }, "candidate_count": len(candidates), "index_sha256": manifest["index_sha256"],
    "historically_fresh_anchors_and_positives": average(independent_anchors),
    "historically_fresh_including_candidate_pool": average(strict_subset),
    "historically_fresh_restricted_pool": {**average(fresh_only_pool), "candidate_counts": sorted({
        row["candidate_count"] for row in fresh_only_pool})}, "seconds": perf_counter() - started}
    result["macro_recall@5"] = macro_recall5(result["by_direction"])
    return result, predictions


def score(metrics):
    return (metrics["overall"]["recall@5"] + metrics["macro_recall@5"]) / 2


def shuffled_groups(rows, seed):
    generator = random.Random(seed)
    while True:
        order = list(rows)
        generator.shuffle(order)
        yield from order


@torch.inference_mode()
def measured_loss(encoder, model, source, resources, rows, temperature):
    model.eval()
    eligible = [row for row in rows if row["hard_negatives"] or row["easy_negatives"]]
    values = [float(contrastive_loss(encoder, model, source, resources, row, temperature)) for row in eligible]
    if any(not math.isfinite(value) for value in values):
        raise RuntimeError("Non-finite validation loss")
    return {"count": len(values), "value": mean(values) if values else None}


def fit(encoder, model, parameters, source, resources, data, provenance, model_spec, original, settings, output, base_metrics):
    optimizer = torch.optim.AdamW(parameters.values(), lr=original["learning_rate"], weight_decay=original["weight_decay"])
    batch_size, temperature = (original[key] for key in ("gradient_accumulation_steps", "temperature"))
    order = shuffled_groups(data["train"], original["seed"])
    stopped, best = None, None
    reference = score(base_metrics)
    stale = 0
    history = []
    times = []
    val_losses = measured_loss(encoder, model, source, resources, data["validation"], temperature)
    write_json(output / "initial_validation_loss.json", val_losses)
    origin = {name: parameter._version for name, parameter in model.named_parameters() if not parameter.requires_grad}
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    interval_loss = []
    with (output / "optimizer_steps.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for step in range(1, settings["max_steps"] + 1):
            group = list(itertools.islice(order, batch_size))
            model.train()
            model.visual.eval()
            step_start = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            values = []
            for row in group:
                loss = contrastive_loss(encoder, model, source, resources, row, temperature)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Non-finite loss at step {step}")
                (loss / batch_size).backward()
                values.append(loss.detach())
            grad = float(torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True))
            if grad <= 0:
                raise RuntimeError(f"Zero gradient at step {step}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            wall = perf_counter() - step_start
            times.append(wall)
            loss = float(torch.stack(values).mean())
            interval_loss.append(loss)
            row = {"step": step, "train_loss": loss, "gradient_norm": grad, "seconds": wall,
                   "query_ids": [item["query_id"] for item in group]}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if step % 10 == 0:
                print(f"Step {step}: loss {loss:.5f}, gradient {grad:.5f}, {wall:.2f}s", flush=True)
            if step % settings["eval_steps"] and step != settings["max_steps"]:
                continue
            digest = save_checkpoint(output, model, step)
            previous_length = encoder.embedder.max_length
            encoder.embedder.max_length = 8192
            metrics, predictions = retrieve(encoder, source, resources, data["validation"], "validation", f"step {step}",
                                            {**model_spec, "adapter_sha256": digest}, output, provenance)
            encoder.embedder.max_length = previous_length
            validation_loss = measured_loss(encoder, model, source, resources, data["validation"], temperature)
            selection_score = score(metrics)
            if selection_score >= reference + settings["min_delta"] - 1e-12:
                reference, stale = selection_score, 0
            else:
                stale += 1
            record = {"step": step, "metrics": metrics, "selection_score": selection_score, "adapter_sha256": digest,
                      "train_loss": mean(interval_loss), "validation_loss": validation_loss, "stale": stale}
            interval_loss.clear()
            history.append(record)
            if best is None or selection_score > best["selection_score"]:
                best = record
                write_json(output / "new_lora_best_validation_predictions.json", predictions)
            if stale >= settings["patience"]:
                stopped = "validation_recall_plateau"
            elif step >= settings["max_steps"]:
                stopped = "maximum_steps"
            write_json(output / "training_progress.json", {"best": best, "history": history, "stop_reason": stopped})
            print(f"Validated {step}: Recall@5 {metrics['overall']['recall@5']:.4%}, Macro {metrics['macro_recall@5']:.4%}, "
                  f"score {selection_score:.5f}, val loss {validation_loss['value']}, wait {stale}, stop {stopped}", flush=True)
            if stopped:
                break
    for name, parameter in model.named_parameters():
        if name in origin and (parameter.requires_grad or parameter._version != origin[name]):
            raise RuntimeError(f"Frozen tensor updated: {name}")
    if best is None or not stopped:
        raise RuntimeError("Training stopped without a validated checkpoint")
    return {"best": best, "history": history, "stop_reason": stopped, "steps": step, "initial_validation_loss": val_losses,
            "training_seconds": sum(times), "training_and_validation_seconds": perf_counter() - started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "optimizer_steps.jsonl").exists():
        raise FileExistsError("Use a new output directory for another experiment")
    base_config, original, settings = (read(Path("configs") / name) for name in (
        "phase2_baseline.json", "phase3_embedding.json", "reorganized_retrieval.json"
    ))
    source = args.storage / "datasets/processed" / base_config["dataset"]
    baseline = base_config["models"]["E0"]
    model_path = args.storage / "models" / baseline["repo"].split("/")[-1] / baseline["revision"]
    weights = model_path / "model.safetensors"
    audit = read(args.collection / "dataset_audit.json")
    files = audit["released_sha256"]
    if file_sha256(weights) != baseline["weight_sha256"] or file_sha256(source / "resources.jsonl") != audit["source_resources_sha256"]:
        raise ValueError("The approved source model or data changed")
    resources = {row["resource_id"]: row for row in checked_rows(args.collection / "resources.jsonl", files["resources.jsonl"])}
    provenance = {row["resource_id"]: row for row in checked_rows(args.collection / "source_components.jsonl", files["source_components.jsonl"])}
    data = {split: checked_rows(args.collection / f"retrieval_{split}.jsonl", files[f"retrieval_{split}.jsonl"]) for split in SPLITS}
    for split, rows in data.items():
        validate_groups(rows, resources, split)
    torch.manual_seed(original["seed"])
    encoder = QwenEncoder(model_path)
    validate, preds = retrieve(encoder, source, resources, data["validation"], "validation", "E0 validation", baseline,
                               args.output, provenance)
    write_json(args.output / "base_validation.json", validate)
    write_json(args.output / "base_validation_predictions.json", preds)
    print(f"E0 validation: R@5 {validate['overall']['recall@5']:.4%}, Macro {validate['macro_recall@5']:.4%}", flush=True)
    live, trainable, modules = build_adapter(encoder, original)
    encoder.embedder.model = live
    results = fit(encoder, live, trainable, source, resources, data, provenance, baseline, original, settings, args.output, validate)
    best = results["best"]
    del encoder, live, trainable
    torch.cuda.empty_cache()
    selected_path = args.output / f"step-{best['step']:04d}"
    if file_sha256(selected_path / "adapter_model.safetensors") != best["adapter_sha256"]:
        raise RuntimeError("Selected adapter checksum differs")
    print(f"Selected step {best['step']}. Final test evaluation can start.", flush=True)

    variants = {"E0": (None, baseline),
                "new_lora": (selected_path, {**baseline, "adapter_sha256": best["adapter_sha256"]})}
    comparison = {}
    for name, (path, spec) in variants.items():
        encode = QwenEncoder(model_path)
        if path is not None:
            encode = load_adapter(encode, path)
        comparison[name] = {"validation": validate if name == "E0" else best["metrics"]}
        for split in (("test",) if name == "E0" else ("validation", "test")):
            evaluated, predictions = retrieve(encode, source, resources, data[split], split, f"{name} {split}", spec, args.output, provenance)
            if name == "new_lora" and split == "validation" and (
                evaluated["overall"] != best["metrics"]["overall"] or evaluated["by_direction"] != best["metrics"]["by_direction"]
            ):
                raise RuntimeError("Reloaded checkpoint did not reproduce validation metrics")
            comparison[name][split] = evaluated
            write_json(args.output / f"{name}_{split}_predictions.json", predictions)
            print(f"{name} {split}: Recall@5 {evaluated['overall']['recall@5']:.4%}, Macro {evaluated['macro_recall@5']:.4%}", flush=True)
        del encode
        torch.cuda.empty_cache()
    if file_sha256(weights) != baseline["weight_sha256"]:
        raise RuntimeError("The original model file changed")
    results.update({"comparison": comparison, "status": "completed", "audit": audit, "training_config": original,
                    "experiment_config": settings, "weight_sha256": baseline["weight_sha256"], "gpu": torch.cuda.get_device_name(),
                    "lora_targets": modules, "wall_seconds": perf_counter() - started,
                    "selection": "Equal mean of whole-query Recall@5 and available-direction Macro Recall@5, validation only.",
                    "saved_checkpoint_reloaded": True})
    write_json(args.output / "reorganized_results.json", results)


if __name__ == "__main__":
    main()
