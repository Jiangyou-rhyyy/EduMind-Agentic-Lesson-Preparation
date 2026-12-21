"""Atomic writes and adapter checkpoint handling."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from edumind.phase2_retrieval import file_sha256


def write_json(path, payload):
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def save_checkpoint(output, model, step, *, replaying=False):
    destination = output / f"step-{step:04d}"
    if destination.exists() and not replaying:
        raise FileExistsError(f"Checkpoint for step {step} is already present")
    with TemporaryDirectory(dir=output) as scratch:
        pending = Path(scratch) / "adapter"
        model.save_pretrained(pending, safe_serialization=True)
        if destination.exists():
            destination.rename(Path(scratch) / "incomplete-adapter")
        pending.rename(destination)
    return file_sha256(destination / "adapter_model.safetensors")
