"""GRPO with per-prompt advantages and a sampled reference KL penalty."""

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor


@torch.no_grad()
def group_advantage(rewards: Tensor) -> Tensor:
    """Standardize each full group [Q,G] before flattening or slicing microbatches."""
    if rewards.ndim != 2 or rewards.size(0) == 0 or rewards.size(1) < 2 or rewards.is_complex():
        raise ValueError("Expected real rewards [Q,G] with Q >= 1 and G >= 2")
    rewards = rewards.float()
    std, mean = torch.std_mean(rewards, dim=1, correction=0, keepdim=True)
    advantages = (rewards - mean) / (std + 1e-6)
    if not (torch.isfinite(std).all() & torch.isfinite(advantages).all()):
        raise FloatingPointError("Non-finite GRPO rewards or group statistics")
    return advantages.masked_fill(std == 0, 0.0)


@dataclass(frozen=True)
class GRPOLoss:
    numerator: Tensor
    denominator: int
    valid_tokens: int
    diagnostics: dict[str, float]

    def mean(self) -> Tensor:
        """Local mean only. Combine numerators and counts before a global reduction."""
        return self.numerator / self.denominator


def grpo_loss(
    new_logp: Tensor,
    old_logp: Tensor,
    ref_logp: Tensor,
    advantages: Tensor,
    mask: Tensor,
    *,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    beta: float = 0.01,
    reduction: Literal["sequence", "token"] = "sequence",
) -> GRPOLoss:
    """Score [B,T] actions with one detached advantage per completion [B].

    B can be a slice of a precomputed rollout. Only the new policy receives
    gradients. Diagnostics always describe valid tokens, regardless of reduction.
    """
    if not 0 <= eps_low < 1 or not math.isfinite(eps_high) or eps_high < 0:
        raise ValueError("Expected 0 <= eps_low < 1 and finite eps_high >= 0")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("Expected finite beta >= 0")
    if reduction not in ("sequence", "token"):
        raise ValueError("Expected sequence or token reduction")
    if mask.ndim != 2 or mask.dtype != torch.bool or not mask.numel():
        raise ValueError("Expected a nonempty boolean action mask [B,T]")
    lengths = mask.sum(dim=1)
    if not (lengths > 0).all():
        raise ValueError("Every completion must have at least one valid action")
    for x in (new_logp, old_logp, ref_logp):
        if x.shape != mask.shape or x.device != mask.device or not x.is_floating_point():
            raise ValueError("Expected floating log probabilities matching mask shape and device")
    if (advantages.shape != lengths.shape or advantages.device != mask.device
            or not advantages.is_floating_point()):
        raise ValueError("Expected floating advantages [B] on the mask device")

    # Remove invalid positions before arithmetic so even NaN padding is harmless.
    rows, cols = mask.nonzero(as_tuple=True)
    new = new_logp[rows, cols].float()
    old = old_logp.detach()[rows, cols].float()
    ref = ref_logp.detach()[rows, cols].float()
    adv = advantages.detach()[rows].float()
    if not torch.isfinite(torch.stack((new.detach(), old, ref, adv))).all():
        raise FloatingPointError("Non-finite GRPO input at a valid action")

    log_ratio = new - old
    ratio = log_ratio.exp()
    raw = ratio * adv
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high) * adv
    x = ref - new
    kl = x.expm1() - x
    loss = -torch.minimum(raw, clipped) + beta * kl
    if reduction == "sequence":
        # Each completion has total weight one, including a sampled EOS.
        numerator = (loss / lengths[rows]).sum()
        denominator = mask.size(0)
    else:
        numerator = loss.sum()
        denominator = new.numel()

    with torch.no_grad():
        stats = {
            "ratio_min": ratio.min(),
            "ratio_mean": ratio.mean(),
            "ratio_max": ratio.max(),
            "clip_fraction": (clipped < raw).float().mean(),
            "outside_fraction": ((ratio < 1 - eps_low) | (ratio > 1 + eps_high)).float().mean(),
            "kl_old_new": -log_ratio.mean(),
            "kl_ref_k3": kl.mean(),
        }
        values = torch.stack(list(stats.values()))
        if not (torch.isfinite(values).all() & torch.isfinite(numerator)
                & torch.isfinite(raw).all() & torch.isfinite(clipped).all()):
            raise FloatingPointError("Non-finite GRPO ratio, surrogate, KL or loss")
    return GRPOLoss(numerator, denominator, new.numel(), dict(zip(stats, values.tolist())))
