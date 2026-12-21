"""Create and validate grouped retrieval data using existing educational resources."""

from collections import Counter, defaultdict
from itertools import combinations, product
import re
from statistics import mean

import numpy as np
from PIL import Image

from .phase1_closeout import literal_alias, normalized, terms, text_overlap
from .phase1_data import stable_id
from .phase2_retrieval import LABELS, media_path, resource_payload, title


MODES = ("text", "image", "slide", "video")
SPLITS = ("train", "validation", "test")
DIRECTIONS = tuple(product(MODES, repeat=2))
GENERIC = re.compile(r"^(?:introduction|lesson summary|external resources|kqed\b)", re.I)


def dedup_components(rows, dataset=None):
    parents = {row["parent_resource_id"]: row["parent_resource_id"] for row in rows}
    duplicate = {row["resource_id"]: row["resource_id"] for row in rows}

    def find(table, key):
        while table[key] != key:
            table[key] = table[table[key]]
            key = table[key]
        return key

    def link(left, right):
        for table, field in ((parents, "parent_resource_id"), (duplicate, "resource_id")):
            first, second = sorted((find(table, left[field]), find(table, right[field])))
            table[second] = first

    matches = Counter(exact_media_matches=0, exact_text_matches=0, near_text_matches=0, near_visual_matches=0,
                      duplicate_video_matches=0)
    fingerprints = {}
    chapter_text = defaultdict(list)
    potential_visual = []
    first_videos = {}
    for row in rows:
        meta = row["metadata"]
        content = normalized(row.get("text") or "")
        for kind, fingerprint in (("exact_media_matches", meta.get("sha256")),
                                  ("exact_text_matches", content if len(content.split()) >= 14 else None),
                                  ("duplicate_video_matches", meta.get("source_sha256") or meta.get("original_video_id"))):
            if not fingerprint:
                continue
            key = kind, fingerprint
            previous = fingerprints.setdefault(key, row)
            if previous["resource_id"] != row["resource_id"] and (kind != "duplicate_video_matches"
                                                                 or previous["parent_resource_id"] != row["parent_resource_id"]):
                link(previous, row)
                matches[kind] += 1
        if len(content.split()) >= 14 and row["modality"] in {"text", "slide"}:
            tokens = content.split()
            chapter_text[row["chapter_id"]].append((row, set(zip(tokens, tokens[1:], tokens[2:]))))
        if dataset and meta.get("dhash") is not None and row["modality"] in {"image", "slide"}:
            potential_visual.append((row, int(meta["dhash"])))
        if dataset and row["modality"] == "video" and meta["frame_paths"]:
            first_videos.setdefault(row["parent_resource_id"], []).append(row)
    for group in chapter_text.values():
        for (left, lt), (right, rt) in combinations(group, 2):
            if find(duplicate, left["resource_id"]) != find(duplicate, right["resource_id"]) and (
                min(len(lt), len(rt)) >= 0.85 * max(len(lt), len(rt)) and text_overlap(lt, rt) >= 0.85
            ):
                link(left, right)
                matches["near_text_matches"] += 1

    thumbnails = {}

    def thumb(path):
        if path not in thumbnails:
            with Image.open(media_path(dataset, path)) as image:
                size = image.width / image.height
                pixels = np.asarray(image.convert("RGB").resize((24, 24), Image.Resampling.LANCZOS), dtype=np.float32)
                thumbnails[path] = size, pixels
        return thumbnails[path]

    def visually_close(left, right):
        left_aspect, left_pixels = thumb(left)
        right_aspect, right_pixels = thumb(right)
        return (abs(left_aspect / right_aspect - 1) <= 0.05
                and min(float(left_pixels.std()), float(right_pixels.std())) > 9
                and np.abs(left_pixels - right_pixels).mean() <= 5)

    for (left, lh), (right, rh) in combinations(potential_visual, 2):
        if ((lh ^ rh).bit_count() <= 3 and find(duplicate, left["resource_id"]) != find(duplicate, right["resource_id"])
                and visually_close(left["file_path"], right["file_path"])):
            link(left, right)
            matches["near_visual_matches"] += 1

    for left_group, right_group in combinations(first_videos.values(), 2):
        for left, right in product(left_group, right_group):
            left_frames, right_frames = (row["metadata"]["frame_paths"] for row in (left, right))
            if len(left_frames) == len(right_frames) and sum(visually_close(a, b) for a, b in zip(left_frames, right_frames)) >= 4:
                link(left, right)
                matches["duplicate_video_matches"] += 1
    return ({row["resource_id"]: find(parents, row["parent_resource_id"]) for row in rows},
            {**matches, "duplicate_key_by_id": {key: find(duplicate, key) for key in duplicate}})


def evidence_labels(row, rules):
    modality = row["modality"]
    if row["metadata"].get("role") == "question_diagram" or row["metadata"].get("closeout_retrieval_focus") is False:
        return []
    heading = title(row)
    words = " ".join(filter(None, (row.get("text"), row.get("caption"), heading if modality != "slide" else "")))
    labels = {key for key in row["knowledge_ids"] if not GENERIC.search(key.rsplit("/", 1)[-1].replace("_", " "))}
    if modality != "video":
        for key, chapters, patterns in rules:
            if row["chapter_id"] in chapters and all(pattern.search(words) for pattern in patterns):
                labels.add(key)
    return sorted(labels)


def relation(anchor, item):
    source, target = set(anchor["knowledge_ids"]), set(item["knowledge_ids"])
    if not source or not target or anchor["resource_id"] == item["resource_id"]:
        return None
    if source & target:
        return "positives"
    if anchor["parent_resource_id"] == item["parent_resource_id"] and (
        not anchor.get("section_id") or anchor.get("section_id") == item.get("section_id")
    ):
        return None
    return "hard_negatives" if anchor["chapter_id"] == item["chapter_id"] else "easy_negatives"


def macro_recall5(direction_scores):
    eligible = [row["recall@5"] for row in direction_scores.values() if row["count"]]
    return mean(eligible) if eligible else None


def payload_for_query(dataset, row, resources):
    if row.get("query") is not None:
        if row["query_modality"] != "text" or not row["query"].strip():
            raise ValueError(f"Invalid text query: {row['query_id']}")
        return {"text": row["query"]}
    anchor = resources[row["query_resource_id"]]
    if anchor["modality"] != row["query_modality"]:
        raise ValueError(f"Incorrect visual query source: {row['query_id']}")
    return resource_payload(dataset, anchor)


def validate_groups(rows, resources, split):
    seen = set()
    for row in rows:
        query_id = row["query_id"]
        provenance = resources[row["query_provenance_id"]]
        if query_id in seen or row["split"] != split or provenance["split"] != split or not row["positives"]:
            raise ValueError(f"Missing or conflicting group: {query_id}")
        seen.add(query_id)
        allowed = {row.get("query_resource_id")}
        source = {**provenance, "knowledge_ids": row["knowledge_ids"]}
        if row.get("query_resource_id") is None:
            source["resource_id"] = query_id
        for field in LABELS:
            if split == "train" and not row[field]:
                raise ValueError(f"Training requires {field}: {query_id}")
            for key in row[field]:
                record = resources[key]
                if (key in allowed or record["split"] != split or record["modality"] != row["target_modality"]
                        or relation(source, record) != field):
                    raise ValueError(f"Invalid training or evaluation judgment: {query_id} {key}")
                allowed.add(key)


def query_edges(resources, duplicate_key, seed):
    """Establish candidate relations before assigning source components to splits."""
    by_topic = defaultdict(list)
    rows = list(resources.values())
    for row in rows:
        for topic in row["knowledge_ids"]:
            by_topic[topic, row["modality"]].append(row)
    emitted = set()
    for source in rows:
        mode = source["modality"]
        if not source["knowledge_ids"]:
            continue
        for target in MODES:
            positives = {candidate["resource_id"] for topic in source["knowledge_ids"] for candidate in by_topic[topic, target]
                         if candidate["resource_id"] != source["resource_id"]
                         and duplicate_key[candidate["resource_id"]] != duplicate_key[source["resource_id"]]
                         and (mode != target or mode != "video" or candidate["parent_resource_id"] != source["parent_resource_id"])}
            if positives:
                limit_key = (source["parent_resource_id"], tuple(source["knowledge_ids"]), target) if mode == "video" else None
                if limit_key and limit_key in emitted:
                    continue
                if limit_key:
                    emitted.add(limit_key)
                yield {"mode": mode, "target": target, "source": source["resource_id"], "topic": None,
                       "positive_ids": sorted(positives)}
    # A small, unique set of text search intents exposes topics with no existing textual source.
    supported_topics = {key for row in rows if row["modality"] == "text" for key in row["knowledge_ids"]}
    for topic in sorted({topic for topic, target in by_topic if target in {"slide", "video"}}):
        for target in ("slide", "video"):
            if target == "slide" and topic in supported_topics:
                continue
            matches = by_topic[topic, target]
            if matches:
                source = min(matches, key=lambda row: stable_id(str(seed), row["resource_id"]))
                yield {"mode": "text", "target": target, "source": source["resource_id"], "topic": topic,
                       "positive_ids": sorted(row["resource_id"] for row in matches)}


def assign_components(resources, edges, exposure, seed):
    """Stratify by possible directed tasks using labels and provenance only."""
    rng = np.random.default_rng(seed)
    ids = sorted({row["component"] for row in resources.values()})
    positions = {identifier: index for index, identifier in enumerate(ids)}
    size = Counter(row["component"] for row in resources.values())
    mass = np.array([size[key] for key in ids])
    parent_keys = {row["component"] for row in resources.values() if row["modality"] == "video"}
    video_positions = np.array([positions[key] for key in sorted(parent_keys)], dtype=int)
    current_src = np.array([positions[resources[row["source"]]["component"]] for row in edges], dtype=int)
    targets_by_edge = [sorted({positions[resources[key]["component"]] for key in edge["positive_ids"]}) for edge in edges]
    lengths = np.array([len(targets) for targets in targets_by_edge])
    src_for_target = np.repeat(current_src, lengths)
    target = np.concatenate(targets_by_edge)
    edge_to_direction = np.array([DIRECTIONS.index((row["mode"], row["target"])) for row in edges], dtype=int)
    offset = np.r_[0, np.cumsum(lengths[:-1])]
    total = np.bincount(edge_to_direction, minlength=len(DIRECTIONS))
    goals = np.array([50 if "video" in direction else 100 for direction in DIRECTIONS])
    weights = np.minimum(total, goals) > 0
    visual_directions = np.array([any(mode in {"slide", "video"} for mode in pair) for pair in DIRECTIONS])
    unique_code = edge_to_direction * len(ids) + current_src
    fresh = np.array([not exposure[key]["used_for_training_or_scored_evaluation"] for key in ids], dtype=float)
    highlighted = np.array([row["modality"] == "slide" for row in resources.values()])
    slide_positions = np.array([positions[row["component"]] for row, relevant in zip(resources.values(), highlighted) if relevant], dtype=int)
    fresh_topics = defaultdict(set)
    for row in resources.values():
        key = row["component"]
        if row["modality"] == "slide" and fresh[positions[key]]:
            for topic in row["knowledge_ids"]:
                fresh_topics[topic].add(key)
    reserved, covered = set(), set()
    for topic, keys in sorted(fresh_topics.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(keys) >= 2 and not (keys & reserved) and len(covered) < 2:
            reserved.update(sorted(keys)[:2])
            covered.add(topic)
    if not reserved:
        raise ValueError("No untouched slide sources share an eligible holdout concept")
    reserve_positions = [positions[key] for key in reserved]
    best_score, best = -float("inf"), None
    for _ in range(2400):
        assignment = rng.choice(3, len(ids), p=(0.72, 0.14, 0.14))
        if len(video_positions) >= 6:
            order = rng.permutation(video_positions)
            assignment[order] = 0
            assignment[order[:2]] = 1
            assignment[order[2:4]] = 2
        assignment[reserve_positions] = 2
        eligible = np.logical_or.reduceat(assignment[src_for_target] == assignment[target], offset)
        tally = np.bincount((assignment[current_src] * len(DIRECTIONS) + edge_to_direction)[eligible],
                           minlength=3 * len(DIRECTIONS)).reshape(3, -1)
        independent = np.bincount(np.unique((assignment[current_src] * len(DIRECTIONS) * len(ids) + unique_code)[eligible]) // len(ids),
                                  minlength=3 * len(DIRECTIONS)).reshape(3, -1)
        enough = np.minimum(tally[0], goals).sum()
        caps = np.maximum(2, np.minimum(14, np.rint(np.minimum(total, goals) / 8)))
        eval_coverage = (np.minimum(tally[1], caps) + np.minimum(tally[2], caps))[weights].sum()
        aligned = np.minimum(tally[1], tally[2])
        proportions = np.bincount(assignment, weights=mass, minlength=3) / mass.sum()
        slides_per_split = np.bincount(assignment[slide_positions], minlength=3)
        if min(proportions) < 0.065 or max(proportions[1:]) > 0.26 or min(slides_per_split) < 20:
            continue
        jointly_supported = (independent[1] >= 2) & (independent[2] >= 2)
        score = enough + 3.2 * eval_coverage + 1.5 * np.minimum(aligned, caps).sum()
        score += 42 * (jointly_supported & visual_directions).sum() + 14 * jointly_supported.sum()
        score += 4 * (fresh * (assignment == 2)).sum() - 100 * np.abs(proportions - [0.76, 0.12, 0.12]).sum()
        if score > best_score:
            best_score, best = score, assignment.copy()
    if best is None:
        raise ValueError("No independent resource assignment supports the requested evaluation pools")
    return {key: SPLITS[int(value)] for key, value in zip(ids, best, strict=True)}


def make_groups(resources, edges, duplicate_key, seed):
    portions = {split: defaultdict(list) for split in SPLITS}
    pool = defaultdict(list)
    for row in resources.values():
        if row["knowledge_ids"]:
            pool[row["split"], row["modality"]].append(row)
    used_text = {}
    for edge in edges:
        mode, target, topic = (edge[k] for k in ("mode", "target", "topic"))
        source = resources[edge["source"]]
        split = source["split"]
        labels = [topic] if topic else source["knowledge_ids"]
        anchor = {**source, "knowledge_ids": labels}
        text = None
        if topic:
            text = f"Find a teaching resource about {topic.rsplit('/', 1)[-1].replace('_', ' ')}."
            anchor["resource_id"] = stable_id(text, source["resource_id"])
        elif mode == "text":
            words = (source.get("text") or "").strip().split()
            if len(words) < 12:
                continue
            text = " ".join(words[:85])
        if text and used_text.get(normalized(text), split) != split:
            continue
        groups = {field: [] for field in LABELS}
        seen_pos = set()
        for identifier in edge["positive_ids"]:
            item = resources[identifier]
            key = item["parent_resource_id"] if target == "video" else duplicate_key[identifier]
            if item["split"] == split and key not in seen_pos and relation(anchor, item) == "positives":
                groups["positives"].append(identifier)
                seen_pos.add(key)
        if not groups["positives"]:
            continue
        num_positives = len(groups["positives"])
        if split == "train":
            groups["positives"] = sorted(groups["positives"], key=lambda key: stable_id(str(seed), source["resource_id"], key))[:3]
        selected_parents = {field: set() for field in LABELS[1:]}
        anchor_words = terms(" ".join(filter(None, (title(source), source.get("text"), source.get("caption")))))
        aliases = [alias for label in labels if (alias := literal_alias(label))]
        for item in sorted(pool[split, target], key=lambda row: stable_id(str(seed), source["resource_id"], row["resource_id"])):
            if min(len(groups[field]) for field in LABELS[1:]) >= 2:
                break
            field = relation(anchor, item)
            if field not in selected_parents or len(groups[field]) >= 2 or item["parent_resource_id"] in selected_parents[field]:
                continue
            if duplicate_key[item["resource_id"]] == duplicate_key[source["resource_id"]]:
                continue
            words = " ".join(filter(None, (title(item), item.get("text"), item.get("caption"))))
            if any(alias.search(words) for alias in aliases) or text_overlap(anchor_words, terms(words)) >= 0.33:
                continue
            groups[field].append(item["resource_id"])
            selected_parents[field].add(item["parent_resource_id"])
        if split == "train" and not all(groups.values()):
            continue
        if text:
            used_text[normalized(text)] = split
        identifier = stable_id("reorganized-v1", text or source["resource_id"], target)
        portions[split][mode, target].append({
            "query_id": identifier, "query": text, "query_modality": mode, "target_modality": target, "split": split,
            "query_resource_id": None if topic else source["resource_id"], "query_provenance_id": source["resource_id"],
            "knowledge_ids": labels, "positive_pool_size": num_positives, **groups,
        })
    return portions


def select_groups(portions, resources, exposure, seed):
    out = {split: [] for split in SPLITS}
    limitations = {}
    for direction in DIRECTIONS:
        group_limit = 50 if "video" in direction else 100
        directions = {split: portions[split][direction] for split in SPLITS}
        unique = {split: len({resources[record["query_provenance_id"]]["component"] for record in rows})
                  for split, rows in directions.items()}
        countable = {split for split, rows in directions.items() if len(rows) >= 2 and unique[split] >= 2}
        sizes = {split: len(rows) for split, rows in directions.items()}
        # Keep rare directions when they have independent anchors, and keep the other directions near 80:10:10.
        train_count = min(group_limit, sizes["train"])
        eval_goal = max(2, round(train_count / 8))
        for split, rows in directions.items():
            if split != "train" and split not in countable:
                continue
            ordered = sorted(rows, key=lambda row: (
                any(exposure[resources[key]["component"]]["used_for_training_or_scored_evaluation"]
                    for key in (row["query_provenance_id"], *row["positives"])) if split == "test" else False,
                stable_id(str(seed), row["query_id"]),
            ))
            selected = []
            sources, seen, topics = set(), set(), Counter()
            limit = train_count if split == "train" else eval_goal
            # Cover different provenance groups before adding a second query from any one group.
            for prefer_unused in (True, False):
                for row in ordered:
                    if len(selected) >= limit:
                        break
                    source = resources[row["query_provenance_id"]]
                    fingerprint = normalized(row["query"]) if row["query"] else row["query_resource_id"]
                    if row["query_id"] in seen or fingerprint in seen or (prefer_unused and source["component"] in sources):
                        continue
                    topic = tuple(row["knowledge_ids"])
                    if topics[topic] >= (6 if split == "train" else 3):
                        continue
                    seen.update((row["query_id"], fingerprint))
                    sources.add(source["component"])
                    topics[topic] += 1
                    selected.append(row)
            out[split].extend(selected)
        limitations["-to-".join(direction)] = {"feasible_groups": sizes, "independent_query_components": unique,
                                               "supported_eval_splits": sorted(countable - {"train"})}
    for split, rows in out.items():
        validate_groups(rows, resources, split)
    return out, limitations
