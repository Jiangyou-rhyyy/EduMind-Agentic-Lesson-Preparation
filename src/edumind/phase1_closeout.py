"""Add training retrieval groups to a frozen Phase 1 resource release."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import re

from .phase1_data import clean_text, stable_id


STOP = set("a an the of for to is are was were be been with from or and in on at by it its can this these".split())
QUERY_RE = re.compile(r"\b(?:this|that|these|those) (?:diagram|image|picture|figure|chart)|\b(?:above|below|following|label [a-z])\b", re.I)
GROUPS = ("positives", "hard_negatives", "easy_negatives")


@lru_cache(maxsize=6000)
def terms(text):
    return frozenset(re.findall(r"[a-z0-9]+", text.lower())) - STOP


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def text_overlap(left, right):
    return len(left & right) / len(left | right) if left and right else 0.0


@dataclass(frozen=True)
class Candidate:
    identifier: str
    split: str
    modality: str
    chapter: str
    parent: str
    labels: frozenset
    evidence: str


def candidate_index(resources, rules):
    by_chapter = defaultdict(list)
    for rule in rules:
        by_chapter[rule["id"].split("/", 1)[0]].append(
            (rule["id"], tuple(re.compile(pattern, re.I) for pattern in rule["patterns"]))
        )
    result = {}
    for row in resources:
        if row["split"] != "train" or row["metadata"].get("role") == "question_diagram":
            continue
        if row["metadata"].get("closeout_retrieval_focus") is False:
            continue
        chapter = row["chapter_id"]
        evidence = clean_text(" ".join(
            str(row.get(key) or "") for key in ("text", "caption")
        ))
        if row["modality"] != "slide":
            evidence = clean_text(f'{row["metadata"].get("title", "")} {evidence}')
        if len(evidence) < 15:
            continue
        labels = set(row["knowledge_ids"])
        if row["modality"] != "video":
            for label, patterns in by_chapter[chapter]:
                if all(pattern.search(evidence) for pattern in patterns):
                    labels.add(label)
        if labels:
            result[row["resource_id"]] = Candidate(
                row["resource_id"], row["split"], row["modality"], chapter,
                row["parent_resource_id"], frozenset(labels), evidence,
            )
    return result


def pick_labels(candidates, knowledge, chapter, query_parent, target, text, *,
                query_resource_id=None, query_modality="text", avoid_labels=frozenset()):
    ranked = {"positives": [], "hard_negatives": [], "easy_negatives": []}
    query_terms = terms(text)
    aliases = [pattern for label in knowledge if (pattern := literal_alias(label))]
    for order, row in enumerate(candidates):
        if row.split != "train" or row.modality != target or row.identifier == query_resource_id:
            continue
        evidence_terms = terms(row.evidence)
        overlap = text_overlap(query_terms, evidence_terms)
        if row.labels & knowledge:
            if target in {"slide", "video", "pdf_page"} and row.parent == query_parent:
                continue
            if target in {"text", "slide", "pdf_page"} and overlap >= 0.82:
                continue
            if query_modality == "image" and target == "image" and row.parent == query_parent:
                continue
            preferred_section = 0 if target == "video" else -len(query_terms & evidence_terms)
            ranked["positives"].append((preferred_section, order, row))
        else:
            if row.parent == query_parent or row.labels & avoid_labels or overlap >= 0.33:
                continue
            if any(pattern.search(row.evidence) for pattern in aliases):
                continue
            field = "hard_negatives" if row.chapter == chapter else "easy_negatives"
            score = -overlap if field == "hard_negatives" else 0
            ranked[field].append((score, stable_id(text or query_resource_id, row.identifier), row))
    kept = {}
    for field, limit in (("positives", 3), ("hard_negatives", 2), ("easy_negatives", 2)):
        by_parent = {}
        for _, _, row in sorted(ranked[field], key=lambda item: item[:2]):
            by_parent.setdefault(row.parent, row.identifier)
            if len(by_parent) == limit:
                break
        kept[field] = list(by_parent.values())
    return kept if all(kept.values()) else None


def validate_additions(rows, candidates):
    ids = set()
    signatures = set()
    for row in rows:
        identifier = row["query_id"]
        knowledge = set(row["knowledge_ids"])
        if row["split"] != "train" or not knowledge or identifier in ids:
            raise ValueError(f"invalid training query: {identifier}")
        ids.add(identifier)
        signature = (
            (row["query_modality"], normalized(row["query"])) if row.get("query")
            else (row["query_modality"], row["query_resource_id"], row["target_modality"])
        )
        if signature in signatures:
            raise ValueError(f"duplicate query: {identifier}")
        signatures.add(signature)
        used = {row.get("query_resource_id")}
        for group in GROUPS:
            if not row[group]:
                raise ValueError(f"empty {group}: {identifier}")
            parents = set()
            for target in row[group]:
                item = candidates[target]
                if item.split != row["split"] or item.modality != row["target_modality"]:
                    raise ValueError(f"cross-split or wrong-modality target: {target}")
                if target in used or item.parent in parents:
                    raise ValueError(f"repeated target or source: {target}")
                used.add(target)
                parents.add(item.parent)
                if bool(knowledge & item.labels) != (group == "positives"):
                    raise ValueError(f"knowledge conflict: {target}")
                if group != "positives":
                    if item.labels.intersection(row.get("excluded_negative_knowledge_ids", [])):
                        raise ValueError(f"knowledge conflict: {target}")
                    if item.parent == row.get("query_parent_resource_id"):
                        raise ValueError(f"negative from the query source: {target}")
                    if (group == "hard_negatives") != (item.chapter == row["chapter_id"]):
                        raise ValueError(f"negative chapter mismatch: {target}")


def literal_alias(identifier):
    name = identifier.split("/", 1)[-1]
    words = [word for word in name.split("_") if word]
    if not words or len(words) > 5 or len("".join(words)) < 5:
        return None
    return re.compile(r"\b" + r"[\s-]+".join(re.escape(word) for word in words) + r"(?:s|es)?\b", re.I)


def ground_question(question, answer, same_lesson):
    """Use an official answer only to locate a clearly matching lesson topic."""
    answer_terms = terms(answer)
    truth_value = answer.lower() in {"true", "false"}
    if not answer_terms or answer.lower() in {"yes", "no"} or re.search(r"\bof the above\b", answer, re.I):
        return None
    query_terms = terms(question)
    if len(query_terms) < 4:
        return None
    choices = {}
    for row in same_lesson:
        evidence_terms = terms(row.evidence)
        if not truth_value and not answer_terms.issubset(evidence_terms):
            continue
        overlap = len(query_terms & evidence_terms)
        if overlap < 3:
            continue
        for label in row.labels:
            pattern = literal_alias(label)
            evidence = 2 if pattern and pattern.search(question) else 1 if pattern and pattern.search(answer) else 0
            if truth_value and evidence != 2 and overlap < 5:
                continue
            score = (overlap, evidence)
            if label not in choices or score > choices[label][0]:
                choices[label] = (score, row)
    ranked = sorted(choices.items(), key=lambda choice: choice[1][0], reverse=True)
    if not ranked or (len(ranked) > 1 and ranked[0][1][0] == ranked[1][1][0]):
        return None
    label, (_, row) = ranked[0]
    return row, label


def query_texts(resources, questions, candidates, rules):
    rule_patterns = {
        rule["id"]: tuple(re.compile(pattern, re.I) for pattern in rule["patterns"])
        for rule in rules
    }
    for row in candidates.values():
        for label in row.labels:
            if label not in rule_patterns and (pattern := literal_alias(label)):
                rule_patterns[label] = (pattern,)

    by_lesson = defaultdict(list)
    for row in resources:
        candidate = candidates.get(row["resource_id"])
        if candidate and row["modality"] == "text":
            by_lesson[row["metadata"].get("lesson_id")].append(candidate)

    def matches(text, labels):
        return sorted(
            label for label in labels if label in rule_patterns
            and all(pattern.search(text) for pattern in rule_patterns[label])
        )

    for item in questions:
        text = clean_text(item["question"])
        if item.get("image_resource_id") or len(terms(text)) < 4 or QUERY_RE.search(text):
            continue
        same_lesson = by_lesson[item["lesson_id"]]
        answer = clean_text(item["answer"])
        explicit = {
            label: row for row in same_lesson for label in matches(text, row.labels)
        }
        if len(explicit) == 1:
            label, row = next(iter(explicit.items()))
            yield text, row, [label], "official_tqa_question", item["question_id"]
            continue
        grounded = ground_question(text, answer, same_lesson)
        if grounded:
            row, label = grounded
            yield text, row, [label], "official_tqa_answer_grounded", item["question_id"]
    for row in resources:
        item = candidates.get(row["resource_id"])
        if not item or item.modality not in {"text", "slide", "pdf_page"}:
            continue
        text = row["text"]
        for fragment in re.split(r"(?<=[.!?])\s+", text):
            fragment = clean_text(fragment)
            if not 5 <= len(terms(fragment)) <= 24 or QUERY_RE.search(fragment):
                continue
            labels = matches(fragment, item.labels)
            if not labels and item.modality == "text" and len(row["knowledge_ids"]) == 1 and not re.match(
                r"^(?:it|they|these|those|this|that|there|for example|in the figure)\b", fragment, re.I
            ):
                native = row["knowledge_ids"][0]
                name = native.split("/", 1)[-1].replace("_", " ")
                label_terms = terms(name)
                if len(label_terms) > 2 and len(label_terms & terms(fragment)) >= len(label_terms) - 1:
                    labels = [native]
            if labels:
                yield fragment, item, labels, "verbatim_resource_sentence", None


def generate_additions(resources, questions, existing, candidates, config, held_out_questions=()):
    by_type = defaultdict(list)
    for item in candidates.values():
        by_type[item.modality].append(item)
    known = {normalized(row["query"]) for row in existing if row.get("query")}
    held_out_texts = [row["question"] for row in held_out_questions] + [
        row["query"] for row in existing if row["split"] != "train" and row.get("query")
    ]
    known.update(normalized(text) for text in held_out_texts)
    held_out_terms = [terms(text) for text in held_out_texts]
    known_image = {(row["query_resource_id"], row["target_modality"]) for row in existing
                   if row["query_modality"] == "image"}
    near_index = defaultdict(list)
    additions = []
    counts = Counter()
    concepts = Counter()
    limits = {"slide": 280, "video": 90, "image": 500, "text": 500, "pdf_page": 65}
    focus = {rule["id"]: rule for rule in config["concepts"]}
    patterns = {
        label: tuple(re.compile(pattern, re.I) for pattern in rule["patterns"])
        for label, rule in focus.items()
    }

    def add(text, anchor, knowledge, origin, question_id, targets, chapter):
        semantic = terms(text or "")
        signature = normalized(text) if text else None
        if signature and (signature in known or any(
            text_overlap(semantic, previous) >= 0.76
            for label in knowledge for previous in near_index[label]
        )):
            return
        if semantic and any(text_overlap(semantic, previous) >= 0.9 for previous in held_out_terms):
            return
        for target in targets:
            if counts[target] >= limits[target] or len(additions) >= config["max_additions"]:
                continue
            if not text and (anchor.identifier, target) in known_image:
                continue
            if any(concepts[target, label] >= 22 for label in knowledge):
                continue
            other = anchor.labels - set(knowledge) if anchor else frozenset()
            # Filter alternatives that are independently evidenced by the actual query.
            excluded = {label for label in other if (pattern := literal_alias(label)) and text and pattern.search(text)}
            if text:
                excluded.update(label for label, cues in patterns.items() if label not in knowledge
                                and all(pattern.search(text) for pattern in cues))
            parent = anchor.parent if anchor else None
            groups = pick_labels(
                by_type[target], set(knowledge), chapter, parent, target, text or "",
                query_resource_id=anchor.identifier if anchor else None,
                query_modality="text" if text else "image", avoid_labels=excluded,
            )
            if not groups:
                continue
            if signature:
                known.add(signature)
                for label in knowledge:
                    near_index[label].append(semantic)
            else:
                known_image.add((anchor.identifier, target))
            concepts.update((target, label) for label in knowledge)
            counts[target] += 1
            additions.append({
                "query_id": stable_id("closeout", signature or anchor.identifier, target),
                "split": "train", "query_resource_id": anchor.identifier if anchor else None,
                "query_parent_resource_id": parent, "query_modality": "text" if text else "image",
                "query": text, "query_file_path": None,
                "target_modality": target, "knowledge_ids": list(knowledge), "chapter_id": chapter,
                "query_source_kind": origin, "query_source_question_id": question_id,
                "excluded_negative_knowledge_ids": sorted(excluded),
                "labeling_method": "phase1_closeout_hard_labels", **groups,
            })
            if text:
                return

    for rule in config["concepts"]:
        label = rule["id"]
        for target, queries in rule.get("queries", {}).items():
            for text in queries:
                add(text, None, [label], "curated_search_intent", None, [target], label.split("/", 1)[0])

    for text, anchor, labels, origin, question_id in query_texts(resources, questions, candidates, config["concepts"]):
        for label in labels:
            target_order = ("slide", "video", "image", "text", "pdf_page") if label in focus else ("image", "text")
            add(text, anchor, [label], origin, question_id, target_order, anchor.chapter)

    for item in by_type["image"]:
        for label in sorted(item.labels):
            add(None, item, [label], "original_image", None, ("slide", "video", "text", "image"), item.chapter)

    by_id = {row["resource_id"]: row for row in resources}
    for row in additions:
        if row["query_modality"] == "image":
            row["query_file_path"] = by_id[row["query_resource_id"]]["file_path"]
    validate_additions(additions, candidates)
    return additions
