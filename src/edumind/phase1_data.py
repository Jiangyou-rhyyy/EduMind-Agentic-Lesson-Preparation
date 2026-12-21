"""Convert official TQA lesson data and reviewed OpenSciEd PDFs into JSONL."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import PurePosixPath
import re


SOURCE_URL = "https://registry.opendata.aws/allenai-tqa/"
SPLITS = ("train", "validation", "test")


def clean_text(value):
    if isinstance(value, dict):
        value = value.get("processedText") or value.get("rawText")
    return " ".join(value.split()) if isinstance(value, str) else ""


def tag(value):
    return "_".join(re.findall(r"[a-z0-9]+", value.lower()))


def stable_id(*parts):
    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:24]


def select_lessons(root, config, limit):
    groups = {}
    chapter_rules = [
        (subject, chapter, re.compile(pattern, re.I))
        for subject, chapter, pattern in config["chapters"]
    ]
    for split in SPLITS:
        candidates = defaultdict(list)
        lessons = json.loads((root / config["tqa_files"][split]).read_bytes())
        for lesson in lessons:
            for subject, chapter, rule in chapter_rules:
                if rule.search(lesson["lessonName"]):
                    candidates[chapter].append((subject, chapter, lesson))
                    break
        groups[split] = []
        # Round-robin so the small test covers more than one science chapter.
        while candidates and len(groups[split]) < limit:
            for chapter in list(candidates):
                if len(groups[split]) == limit:
                    break
                groups[split].append(candidates[chapter].pop(0))
                if not candidates[chapter]:
                    del candidates[chapter]
    return groups


def topic_rows(lesson):
    for key, value in lesson["topics"].items():
        yield key, value["topicName"], value["content"], True
    for name, value in lesson["adjunctTopics"].items():
        if name in {"Introduction", "Lesson Summary"}:
            yield name, name, value["content"], False


def image_specs(lesson):
    for key, name, content, topical in topic_rows(lesson):
        for figure in content.get("figures") or []:
            yield figure.get("imagePath"), "textbook_figure", key, name, clean_text(figure.get("caption")), topical
    for diagram in lesson["instructionalDiagrams"].values():
        yield diagram.get("imagePath"), "teaching_diagram", "", lesson["lessonName"], clean_text(diagram), False
    for question in lesson["questions"].get("diagramQuestions", {}).values():
        yield question.get("imagePath"), "question_diagram", "", lesson["lessonName"], "", False


def safe_image_path(value):
    if not isinstance(value, str):
        return None
    path = PurePosixPath(value)
    prefixes = {"textbook_images", "teaching_images", "question_images", "abc_question_images"}
    if len(path.parts) != 2 or path.parts[0] not in prefixes or "\\" in value or ":" in value:
        return None
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".gif", ".bmp"}:
        return None
    return path


def image_plan(groups, limit):
    by_split = {}
    for split, lessons in groups.items():
        educational, question = {}, {}
        for _, _, lesson in lessons:
            for value, role, *_ in image_specs(lesson):
                if path := safe_image_path(value):
                    target = question if role == "question_diagram" else educational
                    target.setdefault(path, None)
        education_paths = list(educational)
        question_paths = list(question.keys() - educational.keys())
        # Use stable order from the official archive descriptions.
        question_paths.sort()
        paths = []
        for index in range(max((len(education_paths) + 1) // 2, len(question_paths))):
            paths.extend(education_paths[2 * index : 2 * index + 2])
            paths.extend(question_paths[index : index + 1])
        by_split[split] = paths
    result = []
    index = 0
    while len(result) < limit and any(index < len(paths) for paths in by_split.values()):
        for split, paths in by_split.items():
            if index < len(paths) and len(result) < limit:
                result.append((split, paths[index]))
        index += 1
    return result


def knowledge_id(chapter, name):
    key = tag(name)
    if len(key) < 4 or key in {
        "example", "examples", "introduction", "lesson_summary", "review",
        "summary", "questions", "practice", "background", "reading",
    }:
        return None
    if chapter == "thermal_energy" and key in {"evaporation", "evaporation_and_condensation", "evaporative_cooling"}:
        return "thermal_energy/evaporation"
    return f"{chapter}/{key}"


def slide_knowledge(text, rules):
    """Apply only reviewed patterns supported by the text of the individual slide."""
    text = clean_text(text)
    return list(dict.fromkeys(
        rule["id"] for rule in rules
        if all(re.search(pattern, text, re.I) for pattern in rule["patterns"])
    ))


def tqa_questions(lesson, split, chapter, diagrams):
    for category, questions in lesson["questions"].items():
        for question_id, item in questions.items():
            question = clean_text(item.get("beingAsked"))
            options = {
                key.lower(): text for key, value in (item.get("answerChoices") or {}).items()
                if (text := clean_text(value))
            }
            choice = clean_text(item.get("correctAnswer")).lower().strip(".() ")
            image = diagrams.get(item.get("imagePath"))
            if not question or choice not in options or (category == "diagramQuestions" and not image):
                continue
            yield {
                "question_id": question_id, "source": "CK12_TQA", "source_url": SOURCE_URL,
                "split": split, "chapter_id": chapter, "lesson_id": lesson["globalID"],
                "question": question, "options": options, "answer_key": choice,
                "answer": options[choice], "image_resource_id": image,
                "question_type": item.get("questionType"),
            }


def resource(identifier, split, modality, source, source_url, license_id, subject, chapter,
             section, knowledge, *, text="", caption="", file_path=None, parent=None, **metadata):
    return {
        "resource_id": identifier, "split": split, "modality": modality,
        "source": source, "source_url": source_url, "license": license_id,
        "subject": subject, "chapter_id": chapter, "section_id": section,
        "knowledge_ids": [knowledge] if knowledge else [], "text": text, "caption": caption,
        "file_path": file_path, "parent_resource_id": parent, "metadata": metadata,
    }


def token_set(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def deduplicate(rows):
    priority = {name: value for value, name in enumerate(reversed(SPLITS))}
    text_seen = set()
    image_seen = set()
    images = []
    shingles = defaultdict(list)
    retained = []
    rejected = Counter()
    for row in sorted(rows, key=lambda item: priority[item["split"]]):
        if row["modality"] == "text":
            words = re.findall(r"[a-z0-9]+", row["text"].lower())
            exact = tuple(words)
            if exact in text_seen:
                rejected["duplicate_text"] += 1
                continue
            if len(words) >= 16:
                fingerprints = set(zip(words, words[1:], words[2:], words[3:]))
                candidates = {}
                for fingerprint in fingerprints:
                    for identifier, split, previous in shingles[fingerprint]:
                        if split != row["split"]:
                            candidates[identifier] = previous
                if any(len(fingerprints & other) / len(fingerprints | other) >= 0.82
                       for other in candidates.values()):
                    rejected["near_duplicate_text"] += 1
                    continue
                for fingerprint in fingerprints:
                    shingles[fingerprint].append((row["resource_id"], row["split"], fingerprints))
            text_seen.add(exact)
        elif (digest := row["metadata"].get("sha256")) and (perceptual := row["metadata"].get("dhash")) is not None:
            if digest in image_seen:
                rejected["duplicate_image"] += 1
                continue
            if any(split != row["split"] and bin(perceptual ^ value).count("1") <= 3
                   for split, value in images):
                rejected["near_duplicate_image"] += 1
                continue
            image_seen.add(digest)
            images.append((row["split"], perceptual))
        retained.append(row)
    return retained, dict(rejected)


def make_pairs(rows):
    eligible = [
        row for row in rows
        if row["knowledge_ids"] and row["modality"] in {"text", "image", "pdf_page", "slide", "video"}
        and row["metadata"].get("role") != "question_diagram"
    ]
    groups = defaultdict(list)
    for row in eligible:
        groups[row["split"], row["modality"]].append(row)
    for query in eligible:
        if query["modality"] not in {"text", "image"}:
            continue
        knowledge = set(query["knowledge_ids"])
        title = query["metadata"].get("title") or query["caption"]
        if query["modality"] == "text" and not title:
            continue
        anchor_terms = token_set(title)
        for target in ("text", "image", "pdf_page", "slide", "video"):
            positives, hard, easy = [], [], []
            for hit in groups[query["split"], target]:
                if query["resource_id"] == hit["resource_id"]:
                    continue
                hit_title = hit["metadata"].get("title") or hit["caption"]
                overlap = token_set(hit_title) & anchor_terms
                if knowledge.intersection(hit["knowledge_ids"]):
                    positives.append(hit)
                elif query["parent_resource_id"] != hit["parent_resource_id"] and not overlap:
                    if query["chapter_id"] == hit["chapter_id"]:
                        hard.append(hit["resource_id"])
                    else:
                        easy.append(hit["resource_id"])
            if positives and hard and easy:
                prefix = stable_id(query["resource_id"], target)
                distinct_positives = {}
                for hit in positives:
                    key = hit["parent_resource_id"] if target in {"video", "slide", "pdf_page"} else hit["resource_id"]
                    distinct_positives.setdefault(key, hit["resource_id"])
                yield {
                    "query_id": prefix, "split": query["split"],
                    "query_resource_id": query["resource_id"], "query_modality": query["modality"],
                    "query": f"Find material explaining {title}." if query["modality"] == "text" else None,
                    "query_file_path": query.get("file_path") if query["modality"] == "image" else None,
                    "target_modality": target, "knowledge_ids": query["knowledge_ids"],
                    "positives": list(distinct_positives.values())[:3],
                    "hard_negatives": hard[:2], "easy_negatives": easy[:2],
                    "labeling_method": "knowledge_labels_and_title_overlap",
                }
