"""Build offline, template-labeled Verifier examples from anchored textbook seeds."""

import argparse
import json
from pathlib import Path
import random

from edumind.phase2_agent import resource_content
from edumind.planning import normalized
from edumind.records import write_rows
from edumind.verifier_reward import validate_gold


def resolve_tasks(resources, seed):
    topics = {row["section_id"].rsplit("/", 1)[-1][2:]: row for row in resources.values()
              if row["modality"] == "text" and row["section_id"].rsplit("/", 1)[-1].startswith("T_")}
    parent_splits = {}
    for definition in seed:
        source = topics[definition["topic"]]
        if source["split"] != definition["split"] or parent_splits.setdefault(source["parent_resource_id"], source["split"]) != source["split"]:
            raise ValueError(f"Fact source crosses a corpus split: {definition['id']}")
        anchor = normalized(definition["anchor"])
        excerpt = f" {normalized(source['text'][:850])} "
        if len(source["knowledge_ids"]) != 1 or f" {anchor} " not in excerpt:
            raise ValueError(f"Fact source anchor missing for {definition['id']}")
        for fact in definition["facts"]:
            anchors = fact["evidence_anchors"]
            if not anchors or any(f" {normalized(value)} " not in excerpt for value in anchors):
                raise ValueError(f"Fact evidence missing from the tool excerpt: {definition['id']}/{fact['id']}")
        yield {**definition, "resource_id": source["resource_id"],
               "parent_resource_id": source["parent_resource_id"]}


def build_cases(dataset, resources, seeds, claims):
    if set(claims) != {task["id"] for task in seeds}:
        raise ValueError("Claim templates and seed topics disagree")
    cases = []
    for task in resolve_tasks(resources, seeds):
        key = task["id"]
        source, _ = resource_content(dataset, resources[task["resource_id"]])
        doc = {k: source[k] for k in ("ok", "resource_id", "title", "modality", "text", "caption")}
        doc["text"] = doc["text"][:850]
        rng = random.Random(key)
        patterns = [
            ("supported", "also_supported"),
            ("contradicted", "also_supported"),
            ("supported", "unsupported", "also_supported"),
            ("contradicted", "unsupported"),
            ("contradicted", "also_supported", "unsupported"),
            (rng.choice(["supported", "contradicted", "unsupported"]),),
        ]
        for i, pattern in enumerate(patterns):
            gold = [{"text": claims[key][kind] + ".", "label": "supported" if kind == "also_supported" else kind}
                    for kind in pattern]
            rng.shuffle(gold)
            validate_gold(gold)
            parts = [f["text"].rstrip(".") for f in gold]
            explanation = gold[0]["text"]
            if len(parts) > 1:
                second = parts[1] if parts[1].startswith(("P ", "S ")) else parts[1][0].lower() + parts[1][1:]
                explanation = parts[0] + ", and " + second + "."
            if len(parts) > 2:
                explanation += " " + gold[2]["text"]
            cases.append({"id": f"{key}-{i}", "split": task["split"], "origin": "template",
                          "parent_resource_id": task["parent_resource_id"], "request": task["question"],
                          "sources": [doc], "candidate": {"plan": ["A"], "citations": [doc["resource_id"]],
                          "lesson": [{"point": "A", "explanation": explanation}]}, "gold": gold})
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Folder containing resources.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=Path("configs/phase5_fact_seed.json"))
    parser.add_argument("--claims", type=Path, default=Path("configs/phase5_verifier_claims.json"))
    args = parser.parse_args()
    from edumind.phase2_retrieval import load_resources
    cases = build_cases(args.dataset, load_resources(args.dataset),
                        json.loads(args.seeds.read_bytes()), json.loads(args.claims.read_bytes()))
    args.output.mkdir(parents=True, exist_ok=False)
    for split in ("train", "validation", "test"):
        subset = [row for row in cases if row["split"] == split]
        write_rows(args.output / f"{split}.jsonl", subset)
        print(split, len(subset), "lessons,", sum(len(r["gold"]) for r in subset), "facts")
