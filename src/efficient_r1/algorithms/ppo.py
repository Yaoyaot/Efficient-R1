"""Token-level clipped PPO with frozen rollout targets."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PPOLoss:
    policy_sum: torch.Tensor
    value_sum: torch.Tensor
    count: int
    diagnostics: dict[str, float]
    ref_kl_sum: torch.Tensor | None = None

    def mean(self, value_coef: float = 0.5) -> torch.Tensor:
        return (self.policy_sum + value_coef * self.value_sum) / self.count


def ppo_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    new_values: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    ref_logp: torch.Tensor | None = None,
) -> PPOLoss:
    """Sum over valid actions [B,T]. The caller weights reference KL separately."""
    if not 0 < clip_eps < 1:
        raise ValueError("clip_eps must be in (0, 1)")
    if mask.ndim != 2 or mask.dtype != torch.bool or not mask.numel() or not mask.any(dim=1).all():
        raise ValueError("Expected a boolean mask [B,T] with valid actions in every row")
    inputs = [new_logp, old_logp, advantages, new_values, targets]
    if ref_logp is not None:
        inputs.append(ref_logp)
    for x in inputs:
        if x.shape != mask.shape or x.device != mask.device or not x.is_floating_point():
            raise ValueError("Expected floating inputs with the same shape and device as mask")
    dtype = torch.float64 if any(x.dtype == torch.float64 for x in inputs) else torch.float32
    # Exclude padding before subtraction and exponentiation, including NaN sentinels.
    new, old, adv, values, returns, *ref = [x[mask].to(dtype) for x in inputs]
    if not all(torch.isfinite(x).all() for x in (new, old, adv, values, returns, *ref)):
        raise FloatingPointError("Non-finite PPO input at a valid action")

    log_ratio = new - old.detach()
    ratio = log_ratio.exp()
    raw = ratio * adv.detach()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv.detach()
    policy_sum = -torch.minimum(raw, clipped).sum()
    value_sum = 0.5 * (values - returns.detach()).square().sum()
    if not (torch.isfinite(ratio).all() and torch.isfinite(policy_sum) and torch.isfinite(value_sum)):
        raise FloatingPointError("Non-finite PPO ratio or loss")

    ref_kl_sum = None
    if ref:
        diff = ref[0].detach() - new
        ref_kl_sum = (diff.expm1() - diff).sum()
        if not torch.isfinite(ref_kl_sum):
            raise FloatingPointError("Non-finite reference KL")
    with torch.no_grad():
        metrics = {
            "ratio_min": ratio.min().item(),
            "ratio_max": ratio.max().item(),
            "clip_fraction": (clipped < raw).to(dtype).mean().item(),
            "outside_fraction": ((ratio < 1 - clip_eps) | (ratio > 1 + clip_eps)).to(dtype).mean().item(),
            "kl_old_new": -log_ratio.mean().item(),
        }
        if ref_kl_sum is not None:
            metrics["kl_ref_k3"] = ref_kl_sum.item() / new.numel()
    return PPOLoss(policy_sum, value_sum, new.numel(), metrics, ref_kl_sum)
