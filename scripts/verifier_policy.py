"""One frozen backbone, a read-only teaching adapter and an independent fact Verifier."""

import json

import torch
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from edumind.phase2_retrieval import file_sha256


def attach(generator, sft, settings, checkpoint=None):
    """Create the zero-delta policy on G0 BEFORE loading any SFT weights."""
    if isinstance(generator.model, PeftModel):
        raise ValueError("Start from the raw G0 model")
    if checkpoint is None:
        from train_planning import init_lora
        init_lora(generator, settings)
    else:
        generator.model = PeftModel.from_pretrained(generator.model, checkpoint, is_trainable=False)
    model = generator.model
    model.load_adapter(sft, adapter_name="planning", is_trainable=False)
    # A second PEFT injection can round FP32 adapters through a BF16 base.
    for name, directory in (("planning", sft), ("default", checkpoint)):
        if directory is None:
            continue
        original = load_file(directory / "adapter_model.safetensors")
        set_peft_model_state_dict(model, original, adapter_name=name)
        loaded = get_peft_model_state_dict(model, adapter_name=name)
        if loaded.keys() != original.keys() or any(
                not torch.equal(v.detach().cpu(), original[k]) for k, v in loaded.items()):
            raise ValueError(f"Cannot reproduce {name} adapter weights")
    model.set_adapter("default")
    model.eval()
    if checkpoint is not None:
        model.requires_grad_(False)
        return []
    params = [p for name, p in model.named_parameters() if ".default." in name and ".lora_" in name]
    if not params or {id(p) for p in params} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Only the new GRPO LoRA may be optimized")
    return params


def planning_adapter(storage):
    root = storage / "experiments/phase4-planning-v1/ours"
    path = root / "adapter"
    metadata = json.loads((root / "metrics.json").read_bytes())
    if file_sha256(path / "adapter_model.safetensors") != metadata["adapter_sha256"]:
        raise ValueError("Unexpected teaching adapter")
    return path


def check_checkpoint(path, sft, base_hash):
    info = json.loads((path.parent / "metadata.json").read_bytes())
    if info.get("role") != "verifier":
        raise ValueError("Expected a Verifier adapter")
    if (info["base_sha256"] != base_hash
            or info["planning_sha256"] != file_sha256(sft / "adapter_model.safetensors")
            or info["policy_sha256"] != file_sha256(path / "adapter_model.safetensors")):
        raise ValueError("Checkpoint does not match the policy, planning adapter or backbone")
    return info


class Routing:
    """Inference only. Keep both adapters frozen across PEFT switches."""
    def __init__(self, generator, *, judge_tokens):
        self.generator = generator
        self.judge_tokens = judge_tokens

    @torch.no_grad()
    def sft(self, messages):
        model = self.generator.model
        try:
            model.set_adapter("planning")
            model.requires_grad_(False)
            return self.generator(messages)
        finally:
            model.set_adapter("default")
            model.requires_grad_(False)

    @torch.no_grad()
    def verify(self, messages):
        previous = self.generator.max_new_tokens
        try:
            self.generator.max_new_tokens = self.judge_tokens
            return self.generator(messages)
        finally:
            self.generator.max_new_tokens = previous
