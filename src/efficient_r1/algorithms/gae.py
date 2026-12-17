"""Generalized advantage estimation for complete, masked trajectories."""

import torch


@torch.no_grad()
def compute_gae(
    rewards: torch.Tensor,
    old_values: torch.Tensor,
    done: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    *,
    normalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached policy advantages and value targets, both [B,T].

    Each old value predicts return before the corresponding action. Pass per-step
    rewards, with any terminal reward only at the last valid action. A done flag,
    a gap in the mask or the sequence limit ends the trajectory with zero bootstrap.
    For normalization, pass the entire rollout batch before splitting into minibatches.
    """
    if rewards.ndim != 2 or not rewards.numel():
        raise ValueError("Expected a nonempty batch of rewards [B,T]")
    for tensor in (old_values, done, mask):
        if tensor.shape != rewards.shape or tensor.device != rewards.device:
            raise ValueError("All inputs must share shape [B,T] and device")
    if not rewards.is_floating_point() or not old_values.is_floating_point():
        raise ValueError("Expected floating-point rewards and old_values")
    if done.dtype != torch.bool or mask.dtype != torch.bool:
        raise ValueError("Expected boolean done and mask")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0, 1]")
    if not mask.any(dim=1).all():
        raise ValueError("Each trajectory needs at least one valid action")

    dtype = torch.float64 if torch.float64 in (rewards.dtype, old_values.dtype) else torch.float32
    # Clear padding before arithmetic, including non-finite padding sentinels.
    values = old_values.to(dtype).masked_fill(~mask, 0)
    deltas = rewards.to(dtype).masked_fill(~mask, 0) - values
    continues = mask[:, :-1] & ~done[:, :-1] & mask[:, 1:]
    deltas[:, :-1] += gamma * values[:, 1:].masked_fill(~continues, 0)

    advantages = deltas
    for t in range(rewards.size(1) - 2, -1, -1):
        future = advantages[:, t + 1].masked_fill(~continues[:, t], 0)
        advantages[:, t] += gamma * gae_lambda * future

    targets = advantages + values
    if not (torch.isfinite(advantages) & torch.isfinite(targets)).all():
        raise ValueError("Non-finite GAE advantage or value target on a valid action")
    if normalize:
        std, mean = torch.std_mean(advantages[mask], correction=0)
        if not (torch.isfinite(std) & torch.isfinite(mean)):
            raise ValueError("Non-finite advantage statistics")
        advantages = ((advantages - mean) / std.clamp_min(1e-8)).masked_fill(~mask, 0)
    return advantages, targets
