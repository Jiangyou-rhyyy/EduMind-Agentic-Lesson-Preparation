"""Frozen multimodal retrieval over the Phase 1 closeout corpus."""

import hashlib
import importlib.util
import json
import logging
import math
from pathlib import Path
from statistics import mean
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import faiss
import numpy as np
from PIL import Image

from .phase1_data import SPLITS, token_set


MODALITIES = ("text", "image", "pdf_page", "slide", "video")
DIRECTIONS = ("text-to-image", "image-to-text", "text-to-text", "image-to-image")
HELPER_SHA256 = "8ffa74a1a6bb759610c57865ea416fd4daf9936cb787520e1112a3e1d547f36a"
LABELS = ("positives", "hard_negatives", "easy_negatives")
LABELING_METHOD = "knowledge_labels_and_title_overlap"
METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10", "map", "ndcg@5", "ndcg@10")
VIDEO_FRAMES = 6
INDEX_SCHEMA_VERSION = 1
RECIPE = {
    "precision": "bfloat16",
    "attention": "sdpa",
    "device": "cuda",
    "normalization": "float32 L2",
    "text": "source title and passage",
    "image": "RGB image",
    "pdf_page": "RGB rendered page and extracted page text",
    "slide": "RGB rendered slide and extracted slide text",
    "video": f"{VIDEO_FRAMES} sampled RGB frames from the frozen clip, ordered by time",
    "query": "frozen prompt or RGB query image",
    "instruction": "Represent the user's input.",
}


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def title(row):
    return row["metadata"].get("title") or row.get("caption") or ""


def load_resources(dataset):
    rows = read_jsonl(dataset / "resources.jsonl")
    resources = {}
    for row in rows:
        identifier = row["resource_id"]
        if not identifier or identifier in resources:
            raise ValueError(f"Missing or duplicate resource ID: {identifier!r}")
        if row["modality"] not in MODALITIES or row["split"] not in SPLITS:
            raise ValueError(f"Invalid modality or split for resource {identifier}")
        resources[identifier] = row
    if not resources:
        raise ValueError("The resource catalog is empty")
    return resources


def validate_frozen_queries(queries, resources):
    """Check the published heuristic labels against the independent resource catalog."""
    seen_queries = set()
    for row in queries:
        identifier = row["query_id"]
        if not identifier or identifier in seen_queries:
            raise ValueError(f"Missing or duplicate frozen query ID: {identifier!r}")
        seen_queries.add(identifier)
        source_id = row["query_resource_id"]
        source = resources.get(source_id)
        modality = row["query_modality"]
        target = row["target_modality"]
        if row["split"] != "test" or not source or source["split"] != "test" or source["modality"] != modality:
            raise ValueError(f"{identifier}: query resource must match its test split and modality")
        if modality not in ("text", "image") or target not in MODALITIES:
            raise ValueError(f"{identifier}: unsupported query or target modality")
        if modality == "text" and (not (row.get("query") or "").strip() or row.get("query_file_path")):
            raise ValueError(f"{identifier}: missing text prompt or unexpected query media")
        if modality == "image" and (not source["file_path"] or row.get("query_file_path") != source["file_path"]
                                    or row.get("query")):
            raise ValueError(f"{identifier}: image query must use its frozen resource media")
        if row["labeling_method"] != LABELING_METHOD:
            raise ValueError(f"{identifier}: unexpected frozen labeling method")
        knowledge = set(row["knowledge_ids"])
        if not knowledge or knowledge != set(source["knowledge_ids"]):
            raise ValueError(f"{identifier}: query knowledge differs from its resource")
        source_terms = token_set(title(source))
        seen_labels = set()
        for group in LABELS:
            group_ids = row[group]
            if not isinstance(group_ids, list) or not group_ids:
                raise ValueError(f"{identifier} {group}: expected at least one annotated ID")
            for item_id in group_ids:
                reason = None
                item = resources.get(item_id)
                if item_id in seen_labels:
                    reason = "duplicate assigned label"
                elif item_id == source_id:
                    reason = "query resource is ineligible"
                elif not item:
                    reason = "unknown resource"
                elif item["split"] != row["split"]:
                    reason = "split differs from the query"
                elif item["modality"] != target:
                    reason = "modality differs from the target"
                elif item["metadata"].get("role") == "question_diagram":
                    reason = "question diagram was ineligible for frozen labels"
                elif bool(knowledge.intersection(item["knowledge_ids"])) != (group == "positives"):
                    reason = "knowledge overlap conflicts with the frozen label"
                elif group != "positives":
                    if item["parent_resource_id"] == source["parent_resource_id"]:
                        reason = "negative has the same parent resource"
                    elif source_terms.intersection(token_set(title(item))):
                        reason = "negative has title overlap"
                    elif (item["chapter_id"] == source["chapter_id"]) != (group == "hard_negatives"):
                        reason = "negative chapter conflicts with the frozen label"
                if reason:
                    raise ValueError(f"{identifier} {group} {item_id}: {reason}")
                seen_labels.add(item_id)


def load_frozen_queries(dataset, expected_digest, resources):
    path = dataset / "retrieval_test.jsonl"
    digest = file_sha256(path)
    if digest != expected_digest:
        raise ValueError(f"Frozen test query SHA-256 differs from the configured release: {digest}")
    queries = read_jsonl(path)
    if not queries:
        raise ValueError("The frozen retrieval test is empty")
    validate_frozen_queries(queries, resources)
    return queries, digest


def media_path(dataset, relative):
    if not relative:
        raise ValueError("Missing resource media path")
    resolved = (dataset / relative).resolve()
    if not resolved.is_relative_to(dataset.resolve()) or not resolved.is_file():
        raise ValueError(f"Dataset media is missing or outside the release: {relative}")
    return resolved


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def video_frame_paths(row):
    frames = row["metadata"].get("frame_paths", [])
    if len(frames) != VIDEO_FRAMES or len(set(frames)) != VIDEO_FRAMES:
        raise ValueError(f"{row['resource_id']}: expected {VIDEO_FRAMES} distinct sampled video frames")
    return frames


def resource_payload(dataset, row):
    modality = row["modality"]
    words = (row.get("text") or "").strip()
    if modality == "text":
        text = "\n\n".join(part for part in (title(row).strip(), words) if part)
        if not text:
            raise ValueError(f"{row['resource_id']}: empty text resource")
        return {"text": text}
    path = media_path(dataset, row["file_path"])
    if modality == "video":
        return {"video": [rgb(media_path(dataset, frame)) for frame in video_frame_paths(row)]}
    payload = {"image": rgb(path)}
    if modality in ("pdf_page", "slide") and words:
        payload["text"] = words
    return payload


def corpus_fingerprint(dataset, resources):
    paths = set()
    for row in resources.values():
        if row["modality"] != "text":
            paths.add(row["file_path"])
        if row["modality"] == "video":
            paths.update(video_frame_paths(row))
    media = hashlib.sha256()
    for relative in sorted(paths, key=str):
        digest = file_sha256(media_path(dataset, relative))
        media.update(json.dumps([relative, digest], ensure_ascii=False).encode("utf-8") + b"\n")
    return {"resources_sha256": file_sha256(dataset / "resources.jsonl"), "media_sha256": media.hexdigest(),
            "media_files": len(paths), "resource_count": len(resources)}


class RaiseOnVisionError(logging.Handler):
    def emit(self, record):
        # The official helper logs and substitutes a NULL prompt on vision preprocessing errors.
        raise RuntimeError(record.getMessage())


class QwenEncoder:
    def __init__(self, model_path):
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("E0 requires a CUDA device supporting bfloat16")
        self.torch = torch
        torch.cuda.reset_peak_memory_stats()
        helper = model_path / "scripts" / "qwen3_vl_embedding.py"
        if file_sha256(helper) != HELPER_SHA256:
            raise ValueError("The Qwen embedding helper differs from the inspected model revision")
        module_name = "_edumind_qwen3_vl_embedding"
        module_spec = importlib.util.spec_from_file_location(module_name, helper)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
        if not any(isinstance(handler, RaiseOnVisionError) for handler in module.logger.handlers):
            module.logger.addHandler(RaiseOnVisionError(level=logging.ERROR))
        self.embedder = module.Qwen3VLEmbedder(
            model_name_or_path=str(model_path.resolve()), dtype=torch.bfloat16, attn_implementation="sdpa",
            default_instruction=RECIPE["instruction"], num_frames=VIDEO_FRAMES, max_frames=VIDEO_FRAMES,
            local_files_only=True,
        )
        if self.embedder.model.dtype != torch.bfloat16 or self.embedder.model.device.type != "cuda":
            raise RuntimeError("The official embedder did not load in CUDA bfloat16")
        self.embedder.model.requires_grad_(False)

    def __call__(self, items):
        with self.torch.inference_mode():
            embeddings = self.embedder.process(items, normalize=False).float().cpu().numpy()
        if embeddings.ndim != 2 or len(embeddings) != len(items) or not np.isfinite(embeddings).all():
            raise ValueError("The official embedder returned invalid embeddings")
        lengths = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if np.any(lengths <= 0):
            raise ValueError("The official embedder returned a zero embedding")
        return np.ascontiguousarray(embeddings / lengths, dtype=np.float32)

    def peak_bytes(self):
        return self.torch.cuda.max_memory_allocated()


class FlatRetriever:
    def __init__(self, resources, index, encode):
        if index.ntotal != len(resources):
            raise ValueError("FAISS index count differs from the ordered resource catalog")
        self.resources = resources
        self.index = index
        self.encode = encode
        self.resource_ids = tuple(resources)

    def rank(self, embedding, modality=None, split=None, exclude_id=None, top_k=None):
        if modality is not None and modality not in MODALITIES:
            raise ValueError(f"Unrecognized target modality: {modality}")
        if split is not None and split not in SPLITS:
            raise ValueError(f"Unrecognized retrieval split: {split}")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive")
        positions = np.asarray([
            position for position, identifier in enumerate(self.resource_ids)
            if identifier != exclude_id
            and (modality is None or self.resources[identifier]["modality"] == modality)
            and (split is None or self.resources[identifier]["split"] == split)
        ], dtype=np.int64)
        if not len(positions):
            return []
        selector = faiss.IDSelectorBatch(positions)
        parameters = faiss.SearchParameters(sel=selector)
        scores, indices = self.index.search(embedding, len(positions), params=parameters)
        if np.any(indices < 0):
            raise RuntimeError("FAISS did not return every eligible candidate")
        # Ask for the full scoped ranking so ties at a top-k boundary resolve consistently.
        ordered = sorted(zip(scores[0], indices[0]), key=lambda hit: (-hit[0], self.resource_ids[hit[1]]))
        hits = []
        for score, position in ordered[:top_k]:
            identifier = self.resource_ids[position]
            row = self.resources[identifier]
            hits.append({"resource_id": identifier, "modality": row["modality"], "score": float(score),
                         "title": title(row)})
        return hits

    def search(self, query: str | dict, modality: str | None = None, top_k: int = 5, split: str | None = None):
        if isinstance(query, str):
            query = {"text": query.strip()} if query.strip() else {}
        if not isinstance(query, dict) or not query or set(query) - {"text", "image", "video"}:
            raise ValueError("search requires text, a PIL image, or sampled PIL video frames")
        if "text" in query and (not isinstance(query["text"], str) or not query["text"].strip()):
            raise ValueError("query text must be nonempty")
        if "image" in query and not isinstance(query["image"], Image.Image):
            raise ValueError("query image must be an already loaded PIL image")
        if "video" in query:
            frames = query["video"]
            if not isinstance(frames, list) or len(frames) != VIDEO_FRAMES or not all(
                isinstance(frame, Image.Image) for frame in frames
            ):
                raise ValueError(f"query video must contain {VIDEO_FRAMES} sampled PIL frames")
        return self.rank(self.encode([query]), modality=modality, split=split, top_k=top_k)


def ranking_metrics(ranked_ids, positives):
    positives = set(positives)
    if not positives:
        raise ValueError("Ranking metrics require at least one annotated positive")
    ranks = [rank for rank, identifier in enumerate(ranked_ids, 1) if identifier in positives]
    values = {f"recall@{k}": sum(rank <= k for rank in ranks) / len(positives) for k in (1, 5, 10)}
    values["mrr@10"] = 1 / ranks[0] if ranks and ranks[0] <= 10 else 0.0
    values["map"] = sum(matches / rank for matches, rank in enumerate(ranks, 1)) / len(positives)
    for k in (5, 10):
        dcg = sum(1 / math.log2(rank + 1) for rank in ranks if rank <= k)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(positives), k) + 1))
        values[f"ndcg@{k}"] = dcg / ideal
    return values


def summarize_metrics(predictions):
    def summarize(rows):
        return {"count": len(rows), **{name: mean(row["metrics"][name] for row in rows) if rows else None
                                       for name in METRICS}}

    groups = {direction: [] for direction in DIRECTIONS}
    for row in predictions:
        direction = f'{row["query_modality"]}-to-{row["target_modality"]}'
        groups.setdefault(direction, []).append(row)
    return {"overall": summarize(predictions), "by_direction": {key: summarize(rows) for key, rows in groups.items()}}


def _latency(values):
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    p50, p95 = np.percentile(values, [50, 95])
    return {"mean": mean(values), "p50": float(p50), "p95": float(p95)}


def evaluate(dataset, queries, retriever, *, split="test"):
    predictions = []
    paired = {group: [] for group in LABELS}
    encoding_ms, search_ms = [], []
    for row in queries:
        payload = {"text": row["query"]} if row["query_modality"] == "text" else {
            "image": rgb(media_path(dataset, row["query_file_path"]))
        }
        started = perf_counter()
        vector = retriever.encode([payload])
        encoded = perf_counter()
        ranking = retriever.rank(vector, modality=row["target_modality"], split=split,
                                 exclude_id=row["query_resource_id"])
        ended = perf_counter()
        encoding_ms.append((encoded - started) * 1000)
        search_ms.append((ended - encoded) * 1000)
        by_id = {hit["resource_id"]: hit["score"] for hit in ranking}
        scores = {group: [by_id[key] for key in row[group]] for group in LABELS}
        for group, values in scores.items():
            paired[group].append(mean(values))
        predictions.append({
            **row, "candidate_count": len(ranking), "ranking": ranking,
            "metrics": ranking_metrics([hit["resource_id"] for hit in ranking], row["positives"]),
            "annotated_scores": scores, "encoding_ms": encoding_ms[-1], "search_ms": search_ms[-1],
        })
    averages = {group: mean(values) if values else None for group, values in paired.items()}
    report = summarize_metrics(predictions)
    report["paired_cosine"] = {
        "query_count": len(predictions), "positive_mean": averages["positives"],
        "hard_negative_mean": averages["hard_negatives"], "easy_negative_mean": averages["easy_negatives"],
        "positive_minus_hard_mean": None if not predictions else averages["positives"] - averages["hard_negatives"],
        "positive_minus_easy_mean": None if not predictions else averages["positives"] - averages["easy_negatives"],
        "pair_weighted": {
            group: mean(float(score) for row in predictions for score in row["annotated_scores"][group])
            if predictions else None for group in LABELS
        },
    }
    report["performance"] = {"query_encoding_ms": _latency(encoding_ms), "search_ms": _latency(search_ms)}
    for query in ("text", "image"):
        for target in ("slide", "video", "pdf_page"):
            report["by_direction"].setdefault(f"{query}-to-{target}", {"count": 0, **dict.fromkeys(METRICS)})
    return predictions, report


def _read_index(index_dir, resources, spec, corpus):
    with (index_dir / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    expected = {"version": INDEX_SCHEMA_VERSION, "model": spec, "corpus": corpus,
                "recipe": RECIPE, "ordered_resource_ids": list(resources)}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved FAISS index metadata differs from the baseline configuration")
    index_file = index_dir / "index.faiss"
    if file_sha256(index_file) != manifest["index_sha256"]:
        raise ValueError("Saved FAISS index digest does not match the manifest")
    index = faiss.read_index(str(index_file))
    if not isinstance(index, faiss.IndexFlatIP) or index.ntotal != len(resources) or index.d != manifest["dimension"]:
        raise ValueError("Saved FAISS index differs from its declared type or shape")
    return index, manifest


def get_index(dataset, index_dir, resources, spec, encode, batch_size, *, name="E0"):
    corpus = corpus_fingerprint(dataset, resources)
    try:
        index, manifest = _read_index(index_dir, resources, spec, corpus)
        return index, manifest, True
    except (OSError, ValueError, KeyError, RuntimeError):
        pass
    started = perf_counter()
    index = None
    rows = list(resources.values())
    # A homogeneous batch prevents image and video attributes from sharing padding or frame metadata.
    by_modality = {key: [pos for pos, row in enumerate(rows) if row["modality"] == key] for key in MODALITIES}
    matrix = None
    done = 0
    for modality, positions in by_modality.items():
        for offset in range(0, len(positions), batch_size):
            selection = positions[offset:offset + batch_size]
            vectors = np.ascontiguousarray(encode([resource_payload(dataset, rows[pos]) for pos in selection]),
                                           dtype=np.float32)
            if vectors.ndim != 2 or len(vectors) != len(selection) or not np.isfinite(vectors).all():
                raise ValueError(f"Invalid embedding batch for {modality}")
            if matrix is None:
                matrix = np.empty((len(rows), vectors.shape[1]), dtype=np.float32)
            matrix[selection] = vectors
            done += len(selection)
        print(f"{name} indexed {done}/{len(rows)} after {modality}", flush=True)
    if matrix is None:
        raise ValueError("Cannot index an empty resource catalog")
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    index_dir.mkdir(parents=True, exist_ok=True)
    index_file = index_dir / "index.faiss"
    manifest_file = index_dir / "manifest.json"
    with NamedTemporaryFile(dir=index_dir, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        faiss.write_index(index, str(temporary))
        temporary.replace(index_file)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {
        "version": INDEX_SCHEMA_VERSION, "model": spec, "corpus": corpus, "recipe": RECIPE,
        "ordered_resource_ids": list(resources), "index_sha256": file_sha256(index_file),
        "index_bytes": index_file.stat().st_size, "dimension": index.d,
        "index_build_seconds": perf_counter() - started,
    }
    partial = manifest_file.with_suffix(".json.part")
    partial.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(manifest_file)
    return index, manifest, False


def load_retriever(dataset: Path, index_dir: Path, model_path: Path):
    declared = json.loads((index_dir / "manifest.json").read_bytes())["model"]
    if model_path.name != declared["revision"] or model_path.parent.name != declared["repo"].split("/")[-1]:
        raise ValueError("Retriever model snapshot does not match its saved index")
    resources = load_resources(dataset)
    corpus = corpus_fingerprint(dataset, resources)
    index, _ = _read_index(index_dir, resources, declared, corpus)
    return FlatRetriever(resources, index, QwenEncoder(model_path))
