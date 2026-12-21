"""Mine E0-ranked training negatives under the frozen Phase 1 label rules."""

from collections import Counter
from statistics import mean

import numpy as np

from .phase1_closeout import literal_alias, terms, text_overlap
from .phase1_data import token_set
from .phase2_retrieval import LABELS, file_sha256, media_path, read_jsonl, rgb, title


def checked_rows(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Unexpected frozen data file: {path}")
    return read_jsonl(path)


def query_payload(dataset, row):
    if row["query_modality"] == "text" and (row.get("query") or "").strip():
        return {"text": row["query"]}
    if row["query_modality"] == "image":
        return {"image": rgb(media_path(dataset, row["query_file_path"]))}
    raise ValueError(f"Invalid query input: {row['query_id']}")


def check_groups(rows, resources, split):
    query_ids = set()
    for row in rows:
        query_id = row["query_id"]
        source_id = row.get("query_resource_id")
        if row["split"] != split or query_id in query_ids or not row["knowledge_ids"]:
            raise ValueError(f"Invalid or repeated {split} retrieval group: {query_id}")
        query_ids.add(query_id)
        if source_id and resources[source_id]["split"] != split:
            raise ValueError(f"Incorrect source split: {query_id}")
        if row["query_modality"] == "image" and (
            not source_id or resources[source_id]["modality"] != "image"
            or row["query_file_path"] != resources[source_id]["file_path"]
        ):
            raise ValueError(f"Image query differs from its source: {query_id}")
        seen = {source_id}
        for group in LABELS:
            if not row[group]:
                raise ValueError(f"Empty {group}: {query_id}")
            for resource_id in row[group]:
                source = resources[resource_id]
                if (resource_id in seen or source["split"] != split
                        or source["modality"] != row["target_modality"]):
                    raise ValueError(f"Conflicting target {resource_id}: {query_id}")
                seen.add(resource_id)


def negative_label(row, source, candidate, labels, evidence, aliases, query_terms):
    knowledge = set(row["knowledge_ids"])
    excluded = set(row.get("excluded_negative_knowledge_ids", ()))
    chapter = row.get("chapter_id") or source["chapter_id"]
    parent = row.get("query_parent_resource_id") or (source and source["parent_resource_id"])
    if candidate["resource_id"] in row["positives"] or labels & knowledge:
        return None, "same_knowledge_or_positive"
    if not labels or not candidate.get("chapter_id") or candidate["metadata"].get("role") == "question_diagram":
        return None, "insufficient_label_evidence"
    if candidate["parent_resource_id"] == parent:
        return None, "same_source"
    if labels & excluded:
        return None, "explicitly_excluded_knowledge"
    if source and source.get("section_id") and candidate.get("section_id") == source["section_id"]:
        return None, "same_section"
    if (any(alias.search(evidence) for alias in aliases) or text_overlap(query_terms, terms(evidence)) >= 0.33
            or (source and token_set(title(source)) & token_set(title(candidate)))):
        return None, "possible_false_negative"
    return ("hard_negatives" if candidate["chapter_id"] == chapter else "easy_negatives"), None


def mine(dataset, rows, resources, knowledge_rows, retriever, top_k, count, batch_size=8):
    check_groups(rows, resources, "train")
    labels = {identifier: set(row["knowledge_ids"]) for identifier, row in resources.items()}
    for row in knowledge_rows:
        if resources[row["resource_id"]]["split"] != "train":
            raise ValueError("The knowledge overlay contains a non-training record")
        labels[row["resource_id"]].update(row["knowledge_ids"])
    evidence = {identifier: " ".join(filter(None, (title(row), row.get("text"), row.get("caption"))))
                for identifier, row in resources.items()}
    positions = {identifier: index for index, identifier in enumerate(retriever.resource_ids)}
    vectors = retriever.index.reconstruct_n()
    filtered, direction, original_labels, selected_labels = (Counter() for _ in range(4))
    dropped = Counter()
    matched_before, matched_after, all_before = [], [], []
    mined = []
    # The official processor batches homogeneous query inputs just as in E0 indexing.
    by_modality = {modality: [row for row in rows if row["query_modality"] == modality]
                   for modality in ("text", "image")}
    for group in by_modality.values():
        for offset in range(0, len(group), batch_size):
            chunk = group[offset:offset + batch_size]
            embeddings = retriever.encode([query_payload(dataset, row) for row in chunk])
            for row, embedding in zip(chunk, embeddings, strict=True):
                source_id = row.get("query_resource_id")
                source = resources.get(source_id)
                query_terms = terms(row.get("query") or "")
                aliases = [alias for label in row["knowledge_ids"] if (alias := literal_alias(label))]
                hits = retriever.rank(embedding[None, :], modality=row["target_modality"], split="train",
                                      exclude_id=source_id, top_k=top_k)
                scores = {item["resource_id"]: item["score"] for item in hits}
                picked = {"hard_negatives": {}, "easy_negatives": {}}
                original = {identifier for field in picked for identifier in row[field]}
                for identifier in row["hard_negatives"]:
                    original_labels.update(labels[identifier])
                    all_before.append(float(np.dot(embedding, vectors[positions[identifier]])))
                fallback_ids = sorted(original - scores.keys(), key=lambda identifier: (
                    -float(np.dot(embedding, vectors[positions[identifier]])), identifier,
                ))
                for identifier in [*scores, *fallback_ids]:
                    candidate = resources[identifier]
                    field, reason = negative_label(row, source, candidate, labels[identifier], evidence[identifier],
                                                   aliases, query_terms)
                    if reason:
                        filtered[reason] += 1
                        continue
                    parent = candidate["parent_resource_id"] or identifier
                    if parent in picked[field] or len(picked[field]) >= count:
                        continue
                    picked[field][parent] = identifier
                if not all(picked.values()):
                    dropped.update(field for field, values in picked.items() if not values)
                    continue
                updated = {field: list(values.values()) for field, values in picked.items()}
                mined.append({**row, **updated})
                direction[f"{row['query_modality']}-to-{row['target_modality']}"] += 1
                before = [float(np.dot(embedding, vectors[positions[identifier]])) for identifier in row["hard_negatives"]]
                after = [float(np.dot(embedding, vectors[positions[identifier]]))
                         for identifier in updated["hard_negatives"]]
                matched_before.extend(before)
                matched_after.extend(after)
                for identifier in updated["hard_negatives"]:
                    selected_labels.update(labels[identifier])
            if (offset // batch_size + 1) % 20 == 0:
                print(f"Mining {chunk[-1]['query_modality']}: {offset + len(chunk)}/{len(group)}", flush=True)
    check_groups(mined, resources, "train")
    return mined, {
        "training_queries": len(rows), "retained_groups": len(mined), "top_k": top_k,
        "filtered_candidate_pairs": dict(filtered), "dropped_groups_by_missing_label": dict(dropped),
        "by_direction": dict(direction), "hard_before_count_all": len(all_before),
        "hard_before_mean_all": mean(all_before), "hard_before_count_paired_queries": len(matched_before),
        "hard_after_count": len(matched_after), "hard_before_mean_paired_queries": mean(matched_before),
        "hard_after_mean": mean(matched_after), "hard_knowledge_counts_before": dict(original_labels),
        "hard_knowledge_counts_after": dict(selected_labels),
    }
