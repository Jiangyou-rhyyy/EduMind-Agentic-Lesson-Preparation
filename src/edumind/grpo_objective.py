"""Clipped per-token GRPO loss against the frozen backbone."""

import torch


def policy_terms(current, old, reference, advantage, clip, kl_beta):
    ratio = (current - old).exp()
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    difference = reference - current
    kl = difference.expm1() - difference
    return -objective + kl_beta * kl, kl, ratio
