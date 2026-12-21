"""Single-turn Verifier sampling, replay and policy gradients."""

import hashlib
import json
import math

import torch
from transformers import GenerationConfig

from edumind.grpo_objective import policy_terms


def append(path, value):
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def digest_params(model, adapter):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if f".{adapter}." in name and ".lora_" in name:
            digest.update(parameter.detach().cpu().float().numpy().tobytes())
    return digest.hexdigest()


def encode_messages(generator, messages):
    processor = generator.processor
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, video_items, video_kwargs = generator.process_vision_info(
        messages, image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True, return_video_metadata=True,
    )
    videos, metadata = (list(values) for values in zip(*video_items)) if video_items else (None, None)
    return dict(processor(text=[text], images=images, videos=videos, video_metadata=metadata,
                          padding=False, do_resize=False, return_tensors="pt", **video_kwargs))


def action_logp(model, record, device):
    inputs = {key: value.to(device) for key, value in record["context"].items()}
    actions = record["actions"].to(device)
    seed_length = inputs["input_ids"].shape[-1]
    inputs["input_ids"] = torch.cat([inputs["input_ids"], actions[None, :]], dim=-1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    if "mm_token_type_ids" in inputs:
        previous_types = inputs["mm_token_type_ids"]
        inputs["mm_token_type_ids"] = torch.cat([previous_types, previous_types.new_zeros(1, len(actions))], dim=-1)
    prev = torch.arange(seed_length - 1, seed_length + len(actions) - 1, device=device)
    scores = model(**inputs, logits_to_keep=prev, use_cache=False).logits[0].float()
    return scores.log_softmax(dim=-1).gather(-1, actions[:, None]).squeeze(-1)


def sample_turn(generator, messages, max_new_tokens, clip):
    context = encode_messages(generator, messages)
    inputs = {key: tensor.to(generator.device) for key, tensor in context.items()}
    model = generator.model
    model.eval()
    model.set_adapter("default")
    with torch.no_grad():
        distribution = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                        eos_token_id=sorted(generator.eos_ids), pad_token_id=generator.processor.tokenizer.pad_token_id,
                                        max_new_tokens=max_new_tokens)
        sampled_result = model.generate(**inputs, generation_config=distribution, use_model_defaults=False,
                                        return_dict_in_generate=True, output_scores=True)
        sampled = sampled_result.sequences[0, inputs["input_ids"].shape[-1]:].cpu()
        last = next((index + 1 for index, token in enumerate(sampled.tolist()) if token in generator.eos_ids), len(sampled))
        actions = sampled[:last]
        if not len(actions):
            raise ValueError("The policy generated no actions in a rollout turn")
        record = {"context": context, "actions": actions}
        record["old_logp"] = torch.stack([score[0].float().log_softmax(dim=-1)[token]
                                           for score, token in zip(sampled_result.scores, actions.tolist())]).cpu()
        replay = action_logp(model, record, generator.device).cpu()
        difference = (replay - record["old_logp"]).abs()
        initial_ratio = (replay - record["old_logp"]).exp()
        record["sample_replay_max_abs_logp"] = difference.max().item()
        record["sample_replay_mean_abs_logp"] = difference.mean().item()
        record["sample_replay_outside_clip_tokens"] = int(((initial_ratio < 1 - clip) | (initial_ratio > 1 + clip)).sum())
        if not torch.isfinite(difference).all() or record["sample_replay_mean_abs_logp"] > 0.08:
            raise FloatingPointError("The behavior probabilities and replay scores diverged")
        with model.disable_adapter():
            record["reference_logp"] = action_logp(model, record, generator.device).cpu()
    record["raw"] = generator.processor.tokenizer.decode(actions, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return record


def update(generator, episodes, advantages, optimizer, settings, parameters):
    device = generator.device
    model = generator.model
    model.set_adapter("default")
    # Eval mode keeps PEFT dropout disabled so the comparison uses the policy that generated the samples.
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    loss_total, kl_total, max_ratio_change = 0.0, 0.0, 0.0
    clipped_tokens, clip_active, tokens = 0, 0, 0
    for episode, advantage in zip(episodes, advantages.to(device), strict=True):
        count = sum(len(turn["actions"]) for turn in episode["turns"])
        for turn in episode["turns"]:
            logp = action_logp(model, turn, device)
            terms, kl, ratio = policy_terms(logp, turn["old_logp"].to(device), turn["reference_logp"].to(device),
                                            advantage, settings["clip"], settings["kl_beta"])
            weight = count * len(episodes)
            contribution = terms.sum() / weight
            contribution.backward()
            loss_total += contribution.detach().item()
            kl_total += kl.detach().sum().item() / weight
            max_ratio_change = max(max_ratio_change, (ratio.detach() - 1.0).abs().max().item())
            below = ratio.detach() < 1 - settings["clip"]
            above = ratio.detach() > 1 + settings["clip"]
            clipped_tokens += int((below | above).sum())
            clip_active += int(((below & (advantage < 0)) | (above & (advantage > 0))).sum())
            tokens += len(ratio)
    gradient = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True).item()
    if not all(math.isfinite(item) for item in (loss_total, kl_total, gradient)) or gradient <= 0:
        raise FloatingPointError("Inactive or nonfinite GRPO policy update")
    optimizer.step()
    return {"policy_loss": loss_total, "sampled_kl": kl_total, "gradient_norm": gradient,
            "maximum_ratio_deviation": max_ratio_change, "outside_clip_tokens": clipped_tokens,
            "clip_active_tokens": clip_active, "action_tokens": tokens}
