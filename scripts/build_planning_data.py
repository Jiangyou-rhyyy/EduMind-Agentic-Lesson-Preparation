"""Audit G0/G1 planning inputs and build reference trajectories with existing E1 tools."""

import argparse
from collections import Counter
from functools import lru_cache
import itertools
import json
from pathlib import Path
import random
import string

from edumind.records import rows, write_json, write_rows
from edumind.phase2_agent import ToolSet, _validate_tool, resource_content
from edumind.phase4_sft import transform_media
from edumind.planning import LESSON_SYSTEM, audit_seed, decision_masks, plan_text, task_predecessors, topological


TEMPLATES = {
    "train": (
        "Prepare a concise introductory science explanation of {target}.",
        "A student wants to understand {target}. Teach the missing ideas and connect them to this goal.",
        "Write a mini-lesson that builds toward {target} with the needed background first.",
        "Give a short classroom walkthrough for {target}, starting from concepts this student still needs.",
    ),
    "validation": (
        "Outline and teach the ideas a learner needs in order to understand {target}.",
        "Build a short study note explaining {target}. Choose the background ideas that are useful here.",
    ),
    "test": (
        "Draft the explanation I could give this learner about {target}, with the essential ideas introduced in order.",
        "I need a brief science lesson that gets a student to {target}. Pick the relevant concepts and explain them.",
    ),
}

class PlanningTools(ToolSet):
    """Reuse the immutable E1 ranking and restrict both arms to the same split resources."""

    def __init__(self, dataset, resources, search, split, permitted):
        super().__init__(dataset, resources, search, split=split)
        self.permitted = set(permitted)
        self.find = lru_cache(maxsize=512)(self.find)

    def find(self, query, modality, count):
        ranking = self.retriever.search(query, modality=modality, top_k=len(self.resources), split=self.split)
        return [{"resource_id": match["resource_id"], "title": match["title"],
                 "modality": self.resources[match["resource_id"]]["modality"], "score": float(match["score"])}
                for match in itertools.islice((match for match in ranking if match["resource_id"] in self.permitted), count)]

    def execute(self, name, arguments):
        _validate_tool(name, arguments, self.specs)
        if name == "search_resource":
            return {"ok": True, "results": self.find(arguments["query"], arguments.get("modality"), arguments.get("top_k", 5))}, []
        if name == "inspect_resource" and arguments["resource_id"] not in self.permitted:
            raise ValueError("Resource unavailable in this planning split")
        observation, media = super().execute(name, arguments)
        if name == "inspect_resource":
            # Preserve actual tool content with a deterministic excerpt limit in both training and evaluation.
            observation = {key: observation[key] for key in ("ok", "resource_id", "modality", "title", "text", "caption")}
            observation["text"] = observation["text"][:850]
        return observation, media


def toolsets(dataset, resources, retriever, graph):
    permitted = {split: set() for split in TEMPLATES}
    for node in graph["nodes"].values():
        identifiers = {node[key] for key in ("resource_id", "visual_aid_id") if key in node}
        permitted[node["split"]].update(identifiers)
    for group in graph["groups"].values():
        permitted[group["split"]].update(edge["support_resource_id"] for edge in group["edges"])
    return {split: PlanningTools(dataset, resources, retriever, split, identifiers) for split, identifiers in permitted.items()}


def calls_message(content, requests, tool):
    calls = [{"name": name, "arguments": args} for name, args in requests]
    messages = [{"role": "assistant", "content": content, "tool_calls": calls}]
    executed = []
    for call in calls:
        observation, media = tool.execute(call["name"], call["arguments"])
        messages.append({"role": "tool", "content": [{"type": "text", "text": json.dumps(observation)}, *media]})
        executed.append({"call": call, "observation": observation})
    return messages, executed


def task_variants(graph, dataset, resources, seed, calculations=None):
    # Optional local map from source topic to (prompt index, prompt, expression, unit).
    calculations = calculations or {}
    nodes = graph["nodes"]
    rng = random.Random(seed)
    for name, group in graph["groups"].items():
        split = group["split"]
        group_nodes = set(group["nodes"])
        edges = [(row["before"], row["after"]) for row in group["edges"]]
        incoming = {after for _, after in edges}
        for target in sorted(incoming):
            ancestors = task_predecessors(target, edges)
            relevant = ancestors | {target}
            roots = sorted(ancestors - incoming)
            for version, prompt in enumerate(TEMPLATES[split]):
                known = {roots[version % len(roots)]} if roots and version % 2 == 1 else set()
                required = relevant - known
                if len(required) > 5:
                    continue
                distractors = sorted(group_nodes - relevant)
                if len(distractors) < 2:
                    distractors.extend(sorted(node for node in nodes if nodes[node]["split"] == split and node not in group_nodes))
                distractors = rng.sample(distractors, k=2)
                points = sorted(relevant | set(distractors))
                labels = rng.sample(string.ascii_uppercase[:-1], len(points))
                mapping = dict(zip(points, labels))
                options = dict(sorted((label, nodes[node_id]) for node_id, label in mapping.items()))
                order = sorted(required)
                rng.shuffle(order)
                local_edges = [(start, end) for start, end in edges if start in relevant and end in required]
                reference = topological(required, [(start, end) for start, end in local_edges if start in required], order)
                target_node = nodes[target]
                media = []
                visual_id = target_node.get("visual_aid_id") if version % 2 == 0 else None
                if visual_id:
                    _, media = resource_content(dataset, resources[visual_id])
                user = prompt.format(target=target_node["title"])
                calculation = calculations.get(target_node["source_topic"])
                if calculation and calculation[0] == version:
                    _, request, expression, unit = calculation
                    user += f" {request} Use the calculator and include the result with units in the target explanation."
                    arithmetic = {"expression": expression, "unit": unit}
                else:
                    arithmetic = None
                user += "\nAlready mastered: " + (", ".join(nodes[point]["title"] for point in sorted(known)) or "none specified")
                if media:
                    user += "\nAn optional visual teaching aid is attached. Use the passages for claims a visual cannot establish."
                user += "\nLocal choices (point, textbook resource ID):\n"
                user += "\n".join(f"{code} — {node['title']} [{node['resource_id']}]" for code, node in options.items())
                messages = [{"role": "system", "content": LESSON_SYSTEM},
                            {"role": "user", "content": [{"type": "text", "text": user}, *media]}]
                task = {"id": f"{split}-{target_node['source_topic']}-{version}", "split": split, "task": name,
                        "template_id": f"{split}-{version}", "target": mapping[target], "uses_tools": True,
                        "calculation": arithmetic,
                        "visual_id": visual_id, "candidates": options, "required": sorted(mapping[point] for point in required),
                        "known": sorted(mapping[point] for point in known), "edges": [[mapping[a], mapping[b]] for a, b in local_edges],
                        "reference": [mapping[point] for point in reference],
                        "messages": transform_media(messages, dataset, resolve=False)}
                decision_masks(task)
                yield task


def add_reference(task, dataset, resources, tool):
    messages = transform_media(task["messages"], dataset, resolve=True)
    candidates = task["candidates"]
    target = candidates[task["target"]]
    title = resources[target["resource_id"]]["metadata"]["title"]
    query = f"{title}: {target['title']}"
    search, executed = calls_message(plan_text(task["reference"]), [("search_resource", {"query": query, "modality": "text", "top_k": 5})], tool)
    if target["resource_id"] not in {entry["resource_id"] for entry in executed[-1]["observation"]["results"]}:
        return None
    supporting = [candidates[code]["resource_id"] for code in task["reference"]]
    ordered_ids = [target["resource_id"], *[identifier for identifier in supporting if identifier != target["resource_id"]]]
    follow_ups = [("inspect_resource", {"resource_id": identifier}) for identifier in ordered_ids]
    arithmetic = task["calculation"]
    if arithmetic:
        follow_ups.append(("calculate", {"expression": arithmetic["expression"]}))
    opened, more = calls_message("", follow_ups, tool)
    final = {"lesson": [{"point": code, "explanation": candidates[code]["explanation"]} for code in task["reference"]],
             "citations": supporting}
    if arithmetic:
        result = more[-1]["observation"]["result"]
        final["lesson"][-1]["explanation"] += f" In this example the result is {result:g} {arithmetic['unit']}."
        arithmetic = {**arithmetic, "result": result}
    return {**task, "tool_trace": executed + more, "prompt": task["messages"],
            "calculation": arithmetic,
            "messages": transform_media([*messages, *search, *opened, {"role": "assistant", "content": json.dumps(final)}],
                                        dataset, resolve=False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("audit", "pilot", "full"), required=True)
    args = parser.parse_args()
    seed = json.loads(Path("configs/knowledge_dependency_seed.json").read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "audit":
        if not args.dataset:
            parser.error("--dataset is required for audit")
        resources = {row["resource_id"]: row for row in rows(args.dataset / "resources.jsonl")}
        graph = audit_seed(seed, resources)
        write_json(args.output / "dependency_graph.json", graph)
        print(json.dumps(graph["audit"]), flush=True)
        return
    if not args.storage:
        parser.error("--storage is required for executed trajectories")
    from phase4_context import load_project_context

    _, settings, dataset, resources, search, manifest = load_project_context(args.storage)
    graph = audit_seed(seed, resources)
    write_json(args.output / "dependency_graph.json", graph)
    tools = toolsets(dataset, resources, search, graph)
    tasks = sorted(task_variants(graph, dataset, resources, settings["seed"], seed.get("calculations")), key=lambda task: task["id"])
    rng = random.Random(settings["seed"])
    rng.shuffle(tasks)
    if args.mode == "pilot":
        tasks = sorted((task for task in tasks if task["split"] == "train"),
                       key=lambda task: task["visual_id"] is None and task["calculation"] is None)
    generated = {split: [] for split in TEMPLATES}
    excluded = Counter()
    for task in tasks:
        split = task["split"]
        if args.mode == "pilot" and len(generated["train"]) >= settings["pilot_trajectories"]:
            break
        if split == "test":
            # Test prompts are frozen separately and never used as supervised trajectories.
            generated[split].append(task)
            continue
        prepared = add_reference(task, dataset, resources, tools[split])
        if prepared is None:
            excluded[split] += 1
        else:
            generated[split].append(prepared)
    for split, selected in generated.items():
        name = f"planning_{split}.jsonl" if args.mode == "full" else "planning_pilot.jsonl"
        if args.mode == "pilot" and split != "train":
            continue
        write_rows(args.output / name, sorted(selected, key=lambda task: task["id"]))
    audit = {"count": {name: len(items) for name, items in generated.items()}, "excluded_search_miss": dict(excluded),
             "targets": {name: len({task["candidates"][task["target"]]["knowledge_id"] for task in items}) for name, items in generated.items()},
             "vision": {name: dict(Counter(resources[row["visual_id"]]["modality"] for row in items if row["visual_id"]))
                        for name, items in generated.items()}, "frozen_retrieval": manifest["index_sha256"],
             "e1_adapter_sha256": manifest["model"]["adapter_sha256"]}
    write_json(args.output / f"planning_{args.mode}_audit.json", audit)
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
