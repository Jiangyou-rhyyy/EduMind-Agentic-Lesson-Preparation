"""Resolve the frozen Phase 4 inputs and dedicated E1 retrieval index."""

import argparse
import json
from pathlib import Path

from edumind.phase2_retrieval import FlatRetriever, QwenEncoder, corpus_fingerprint, file_sha256, get_index, load_resources, _read_index


def inputs(storage):
    base = json.loads(Path("configs/phase2_baseline.json").read_bytes())
    settings = json.loads(Path("configs/phase4_sft.json").read_bytes())
    dataset = storage / "datasets/processed" / base["dataset"]
    if file_sha256(dataset / "resources.jsonl") != base["expected_resources_sha256"]:
        raise ValueError("Unexpected v03 resource catalog")
    return base, settings, dataset, load_resources(dataset)


def model_path(storage, spec):
    return storage / "models" / spec["repo"].split("/")[-1] / spec["revision"]


def retriever(storage, base, dataset, resources, directory, *, build=False):
    from edumind.phase3_embedding import load_adapter

    previous = storage / "experiments/reorganized-retrieval-v1"
    best = json.loads((previous / "reorganized_results.json").read_bytes())["best"]
    adapter = previous / f"step-{best['step']:04d}"
    if file_sha256(adapter / "adapter_model.safetensors") != best["adapter_sha256"]:
        raise ValueError("Unexpected standard E1 adapter")
    spec = base["models"]["E0"]
    path = model_path(storage, spec)
    if file_sha256(path / "model.safetensors") != spec["weight_sha256"]:
        raise ValueError("Unexpected embedding base weights")
    encoder = load_adapter(QwenEncoder(path), adapter)
    manifest_spec = {**spec, "role": "phase4-standard-E1", "adapter_sha256": best["adapter_sha256"]}
    target = directory / "e1_index"
    if build:
        index, manifest, _ = get_index(dataset, target, resources, manifest_spec, encoder, 8, name="Phase 4 E1")
    else:
        index, manifest = _read_index(target, resources, manifest_spec, corpus_fingerprint(dataset, resources))
    return FlatRetriever(resources, index, encoder), manifest


def load_project_context(storage):
    base, _, dataset, resources = inputs(storage)
    settings = json.loads(Path("configs/phase4_planning.json").read_bytes())
    search, manifest = retriever(storage, base, dataset, resources, storage / "experiments/phase4-sft")
    if manifest["index_sha256"] != settings["expected_e1_index_sha256"]:
        raise ValueError("The frozen E1 FAISS index differs from the planning configuration")
    return base, settings, dataset, resources, search, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base, _, dataset, resources = inputs(args.storage)
    _, manifest = retriever(args.storage, base, dataset, resources, args.output, build=True)
    print(f"Phase 4 E1 index verified: {manifest['corpus']['resource_count']} resources", flush=True)
