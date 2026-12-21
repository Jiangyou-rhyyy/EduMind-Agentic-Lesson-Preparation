"""Single inference entry for EduMind lessons, QA and multimodal probes."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phase4_context import load_project_context
from edumind.records import rows, write_json, write_rows
from edumind.graph_store import connect
from edumind.harness import AgentHarness, inference_cost
from edumind.hybrid import HybridTools
from edumind.phase2_agent import MAX_SEARCH_RESULTS, QwenGenerator, summarize
from edumind.phase2_retrieval import file_sha256
from edumind.phase4_sft import transform_media
from evaluate_phase4_sft import probe_metrics, score_probe
from evaluate_planning import evaluate


def load_generator(storage, base, variant, tokens):
    from phase4_context import model_path

    spec = base["models"]["G0"]
    path = model_path(storage, spec)
    if file_sha256(path / "model.safetensors") != spec["weight_sha256"]:
        raise ValueError("Unexpected generator weights")
    generator = QwenGenerator(path, max_new_tokens=tokens)
    if variant == "g0":
        return generator, None
    from peft import PeftModel

    experiments = storage / "experiments"
    if variant == "g1":
        run = experiments / "phase4-sft/formal"
        expected = json.loads((run / "training_metrics.json").read_bytes())["best_adapter_sha256"]
    else:
        run = experiments / "phase4-planning-v1" / variant
        expected = json.loads((run / "metrics.json").read_bytes())["adapter_sha256"]
    adapter = run / "adapter"
    if file_sha256(adapter / "adapter_model.safetensors") != expected:
        raise ValueError(f"Unexpected {variant} adapter")
    generator.model = PeftModel.from_pretrained(generator.model, adapter).eval()
    return generator, expected


def demo(harness, topic):
    started = perf_counter()
    state = harness.run([{"role": "user", "content": f"Teach {topic}."}])
    answer = json.loads(state["answer"]) if state["answer"] else None
    return {"topic": topic, "stop": state["stop"], "answer": answer, "seconds": perf_counter() - started,
            "batches": state["batches"], "reviews": state["reviews"], "raw_turns": state["turns"], "tool_calls": state["calls"]}


def run(args, graph):
    base, settings, dataset, resources, search, manifest = load_project_context(args.storage)
    graph.check_catalog(manifest["corpus"]["resources_sha256"])
    planning = args.task == "planning"
    lesson = planning or args.task == "demo"
    variant = args.variant or ("ours" if lesson else "g1")
    split = args.split
    limits = dict(top_k=args.top_k, max_actions_per_step=args.max_actions_per_step,
                  max_planner_steps=args.max_planner_steps)
    tools = HybridTools(dataset, resources, search, graph, split=split, planning=planning or variant == "verifier-grpo")
    if variant == "verifier-grpo":
        from verifier_policy import Routing, attach, check_checkpoint, planning_adapter

        sft = planning_adapter(args.storage)
        info = check_checkpoint(args.verifier_adapter, sft, base["models"]["G0"]["weight_sha256"])
        if info["index_sha256"] != manifest["index_sha256"]:
            raise ValueError("Unexpected retrieval index for Verifier")
        generator, _ = load_generator(args.storage, base, "g0", settings["max_new_tokens"])
        attach(generator, sft, settings, args.verifier_adapter)
        router = Routing(generator, judge_tokens=info["settings"]["max_new_tokens"])
        harness = AgentHarness(router.sft, tools, fact_verifier=router.verify,
                               review_alpha=args.review_alpha, review_seed=args.review_seed, **limits)
        adapter_sha = info["policy_sha256"]
    else:
        generator, adapter_sha = load_generator(args.storage, base, variant, settings["max_new_tokens"] if lesson else 192)
        harness = AgentHarness(generator, tools, **limits)
    generator.reset_peak_memory()
    source = None
    if args.task == "demo":
        predictions = [demo(harness, args.topic)]
        metrics = {"stop": predictions[0]["stop"]}
        summary = {key: predictions[0][key] for key in ("stop", "answer")}
        if summary["stop"] == "adaptive_stop":
            last = predictions[0]["reviews"][-1]
            summary.update(unapproved_draft=json.loads(last["candidate"]), errors=last["errors"])
        print(json.dumps(summary, ensure_ascii=False))
    elif planning:
        source = args.storage / "experiments/phase4-planning-v1" / f"planning_{split}.jsonl"
        tasks = rows(source)
        if any(task["split"] != split for task in tasks):
            raise ValueError("Unexpected planning split")
        metrics, predictions = evaluate(tasks[:args.limit], dataset, harness.run)
    elif args.task == "qa":
        source = dataset / "qa_test.jsonl"
        tasks = rows(source)
        if (file_sha256(source) != base["expected_test_qa_sha256"] or len(tasks) != 180
                or any(item["split"] != split for item in tasks)):
            raise ValueError("Unexpected frozen QA data")
        predictions = [harness.question(item) for item in tasks[:args.limit]]
        metrics = summarize(predictions)
    else:
        folder = args.storage / "experiments/phase4-sft"
        source = folder / "sft_tool_probe.jsonl"
        audit = json.loads((folder / "sft_data_audit.json").read_bytes())
        if file_sha256(source) != audit["files"][source.name]:
            raise ValueError("Unexpected probe data")
        predictions = []
        for entry in rows(source)[:args.limit]:
            item = entry["item"]
            visual = item["split"] == "evaluation" and item["task"] in {"slide_qa", "video_qa"}
            if item["split"] != split and not visual:
                raise ValueError("Unexpected probe split")
            messages = transform_media(entry["messages"], dataset, resolve=True)
            predictions.append(score_probe(item, harness.question(item, initial_messages=messages)))
        metrics = probe_metrics(predictions)

    report = {"task": args.task, "split": split, "variant": variant, "metrics": metrics,
              "cost": inference_cost(predictions), "gpu": generator.gpu_metrics(),
              "index_sha256": manifest["index_sha256"], "adapter_sha256": adapter_sha,
              "dataset_sha256": file_sha256(source) if source else None,
              "top_k": harness.top_k, "max_actions_per_step": harness.max_actions_per_step,
              "max_planner_steps": harness.max_planner_steps}
    if variant == "verifier-grpo":
        report.update(planning_sha256=info["planning_sha256"], verifier_sha256=adapter_sha,
                      review_alpha=harness.review_alpha, review_seed=args.review_seed)
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"{args.task}_{variant}_{split}"
    if args.limit:
        name += f"_first{args.limit}"
    write_rows(args.output / f"{name}_predictions.jsonl", predictions)
    write_json(args.output / f"{name}.json", report)
    print(json.dumps(report, ensure_ascii=False))
    if all(row.get("stop") == "inference_error" for row in predictions):
        raise RuntimeError("All episodes failed. Inspect the saved trajectories.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("demo", "planning", "qa", "probes"))
    parser.add_argument("--storage", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/agent"))
    parser.add_argument("--topic", default="movement of air masses")
    parser.add_argument("--variant", choices=("g0", "g1", "base", "ours", "verifier-grpo"))
    parser.add_argument("--verifier-adapter", type=Path, help="Fact Verifier checkpoint adapter directory")
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--top-k", type=int, default=3, choices=range(1, MAX_SEARCH_RESULTS + 1),
                        help="Maximum new sources read per retrieval (default: 3)")
    parser.add_argument("--max-actions-per-step", type=int, default=5,
                        help="Maximum requests per Planner batch (default: 5)")
    parser.add_argument("--review-alpha", type=float, default=0.5, help="Verifier continuation decay")
    parser.add_argument("--review-seed", type=int, help="Reproduce Verifier draws for a fixed run order")
    parser.add_argument("--max-planner-steps", type=int, default=3)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.verifier_adapter and args.variant is None:
        args.variant = "verifier-grpo"
    if (args.variant == "verifier-grpo") != bool(args.verifier_adapter):
        parser.error("Use --variant verifier-grpo together with --verifier-adapter")
    if args.variant == "verifier-grpo" and args.task not in {"demo", "planning"}:
        parser.error("This adapter is trained for lesson tasks (demo or planning)")
    if min(args.max_actions_per_step, args.max_planner_steps) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Limits must be positive")
    args.split = args.split or ("validation" if args.task in {"planning", "probes"} else "test")
    if (args.task == "qa" and args.split != "test") or (args.task == "probes" and args.split != "validation"):
        parser.error("Frozen QA uses test and probes use validation")
    if args.task == "demo" and not args.topic.strip():
        parser.error("Provide a non-empty topic")
    with connect() as graph:
        run(args, graph)


if __name__ == "__main__":
    main()
