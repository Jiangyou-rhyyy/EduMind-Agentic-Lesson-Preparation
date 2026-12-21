"""Knowledge prerequisite audit, reference generation and uncorrected plan scoring."""

from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
import re


LESSON_SYSTEM = (
    "You are EduMind, a science teaching assistant. Make a short instructional plan using the local point codes. "
    "Start with <plan> on its own line. Write one uppercase point code per line in teaching order, followed by Z "
    "on its own line and then </plan>. Z ends the plan. Teach the required missing prerequisites before dependent points. "
    "Exclude points the learner knows and unrelated candidates. Use search_resource to look for the target, then "
    "inspect source passages for your lesson. Include no facts based solely on missing media or inferred audio. "
    'Finish with one JSON object {"lesson":[{"point":"A","explanation":"A short explanation"}],'
    '"citations":["resource_id"]}. The lesson entries must follow your plan and cite only resources you inspected.'
)


END = "Z"
PLAN = re.compile(r"<plan>\s*(.*?)\s*</plan>", re.DOTALL)


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def topological(nodes, edges, priority=None):
    order = {node: index for index, node in enumerate(priority if priority is not None else sorted(nodes))}
    incoming = dict.fromkeys(nodes, 0)
    outgoing = defaultdict(list)
    for start, end in edges:
        incoming[end] += 1
        outgoing[start].append(end)
    queue = [(order[node], node) for node, degree in incoming.items() if degree == 0]
    heapify(queue)
    result = []
    while queue:
        _, node = heappop(queue)
        result.append(node)
        for child in outgoing[node]:
            incoming[child] -= 1
            if incoming[child] == 0:
                heappush(queue, (order[child], child))
    if len(result) != len(incoming):
        raise ValueError("Knowledge dependencies contain a directed cycle")
    return result


def audit_seed(seed, resources):
    by_topic = {}
    for row in resources.values():
        prefix, _, identifier = row["section_id"].rpartition("/")
        if row["modality"] == "text" and prefix.startswith("L_") and re.fullmatch(r"T_\d+", identifier):
            topic = identifier[2:]
            if topic in by_topic:
                raise ValueError(f"Ambiguous textbook topic {topic}")
            by_topic[topic] = row
    groups, nodes = {}, {}
    parent_splits, knowledge_splits, evidence_splits = {}, {}, {}
    kept = set()
    for name, group in seed["groups"].items():
        split = group["split"]
        identifiers = {edge[role] for edge in group["edges"] for role in ("before", "after")}
        local = {}
        for topic in sorted(identifiers):
            row = by_topic[topic]
            tags = row["knowledge_ids"]
            if len(tags) != 1 or row["split"] != split:
                raise ValueError(f"Invalid or ambiguous knowledge mapping for {name}/{topic}")
            knowledge_id = tags[0]
            parent = row["parent_resource_id"]
            if parent_splits.setdefault(parent, split) != split or knowledge_splits.setdefault(knowledge_id, split) != split:
                raise ValueError(f"Shared source or knowledge point across splits at {topic}")
            if knowledge_id in nodes:
                raise ValueError(f"Duplicate topic ownership for {knowledge_id}")
            local[topic] = knowledge_id
            nodes[knowledge_id] = {**seed["nodes"][topic], "knowledge_id": knowledge_id, "source_topic": topic,
                                   "group": name, "split": split, "subject_id": row["subject"],
                                   "chapter_id": row["chapter_id"], "section_id": row["section_id"],
                                   "resource_id": row["resource_id"], "parent_resource_id": parent}
            evidence_splits[row["resource_id"]] = split
        edges = []
        for record in group["edges"]:
            before, after = (local[record[key]] for key in ("before", "after"))
            source = by_topic[record["support_topic"]]
            literal = normalized(record["anchor"])
            if before == after or (before, after) in kept:
                raise ValueError(f"Repeated or reflexive edge in {name}: {before}, {after}")
            if source["split"] != split or parent_splits.setdefault(source["parent_resource_id"], split) != split:
                raise ValueError(f"Dependency evidence crosses splits in {name}")
            if not literal or f" {literal} " not in f" {normalized(source['text'])} " or not record["reason"].strip():
                raise ValueError(f"Missing textbook anchor for {name}/{record['before']}/{record['after']}")
            kept.add((before, after))
            evidence_splits[source["resource_id"]] = split
            edges.append({"before": before, "after": after, "type": "PREREQUISITE_OF", "reason": record["reason"],
                          "support_resource_id": source["resource_id"], "support_section_id": source["section_id"],
                          "support_source_url": source["source_url"], "anchor": record["anchor"],
                          "review_status": "source_matched_editorial_proposal"})
        groups[name] = {"split": split, "nodes": sorted(local.values()), "edges": edges}
    topological(nodes, kept)
    for topic, resource_id in seed.get("visual_aids", {}).items():
        knowledge_id = by_topic[topic]["knowledge_ids"][0]
        node = nodes[knowledge_id]
        asset = resources[resource_id]
        split = node["split"]
        if asset["split"] != split or asset["modality"] not in {"image", "slide", "video"}:
            raise ValueError(f"Ineligible visual aid for {topic}")
        if parent_splits.setdefault(asset["parent_resource_id"], split) != split:
            raise ValueError(f"Visual parent crosses splits at {topic}")
        node["visual_aid_id"] = resource_id
    texts = []
    for identifier, split in evidence_splits.items():
        words = normalized(resources[identifier]["text"]).split()
        shingles = set(zip(words, words[1:], words[2:]))
        if shingles:
            texts.append((identifier, split, shingles))
    maximum = 0.0
    for index, (identifier, split, left) in enumerate(texts):
        for other, other_split, right in texts[index + 1:]:
            if split == other_split:
                continue
            similarity = len(left & right) / len(left | right)
            maximum = max(maximum, similarity)
            if similarity >= 0.85:
                raise ValueError(f"Near-duplicate textbook evidence across splits: {identifier}, {other}")
    split_notes = {}
    for split in ("train", "validation", "test"):
        split_groups = [group for group in groups.values() if group["split"] == split]
        split_nodes = [node for node in nodes.values() if node["split"] == split]
        split_notes[split] = {"nodes": len(split_nodes), "edges": sum(len(group["edges"]) for group in split_groups),
                              "topics": len(split_groups), "source_parents": sum(value == split for value in parent_splits.values()),
                              "visual_aids": dict(Counter(resources[node["visual_aid_id"]]["modality"]
                                                         for node in split_nodes if "visual_aid_id" in node))}
    return {"nodes": nodes, "groups": groups, "audit": {"splits": split_notes, "nodes": len(nodes), "edges": len(kept),
            "max_cross_split_text_shingle_jaccard": maximum, "cross_split_source_overlaps": 0,
            "cross_split_knowledge_overlaps": 0, "invalid_or_cyclic_edges": 0}}


def task_predecessors(target, edges):
    incoming = defaultdict(set)
    for before, after in edges:
        incoming[after].add(before)
    ancestors, waiting = set(), [target]
    while waiting:
        node = waiting.pop()
        for parent in incoming[node] - ancestors:
            ancestors.add(parent)
            waiting.append(parent)
    return ancestors


def legal_codes(task, chosen):
    selected = set(chosen)
    if len(selected) != len(chosen) or not selected <= set(task["required"]):
        raise ValueError("Teacher-forced prefix contains a duplicate or irrelevant point")
    remaining = set(task["required"]) - selected
    if not remaining:
        return {END}
    ready = remaining.copy()
    known = set(task["known"])
    for before, after in task["edges"]:
        if before not in selected and before not in known:
            ready.discard(after)
    return ready


def decision_masks(task):
    candidates = sorted(set(task["candidates"]) | {END})
    prefix = []
    masks = []
    for decision in [*task["reference"], END]:
        valid = legal_codes(task, prefix)
        if not valid or decision not in valid:
            raise ValueError(f"Invalid reference prefix for {task['id']}: {prefix} -> {decision}")
        masks.append([code in valid for code in candidates])
        prefix.append(decision)
    return candidates, masks


def plan_text(codes):
    return "<plan>\n" + "\n".join([*codes, END]) + "\n</plan>"


def parse_plan(text):
    matches = PLAN.findall(text)
    if len(matches) != 1:
        return [], False
    steps = [line.strip() for line in matches[0].splitlines() if line.strip()]
    finished = bool(steps) and steps[-1] == END and steps.count(END) == 1
    return (steps[:-1] if finished else steps), finished


def score_plan(task, predicted, finished):
    required = set(task["required"])
    hits = len(required & set(predicted))
    positions = {}
    for index, code in enumerate(predicted):
        positions.setdefault(code, index)
    evaluable_edges = [(start, end) for start, end in task["edges"] if end in positions and start not in task["known"]]
    violations = sum(start not in positions or positions[start] > positions[end] for start, end in evaluable_edges)
    complete = finished and not violations and len(predicted) == len(required) and set(predicted) == required
    return {"planning_f1": 2 * hits / (len(required) + len(predicted)), "coverage": hits / len(required),
            "edge_violations": violations, "evaluable_edges": len(evaluable_edges), "complete_valid_plan": complete,
            "finished": finished, "invalid_or_repeated_steps": len(predicted) - hits}
