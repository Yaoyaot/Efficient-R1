"""Score-function loss: average trajectories, sum valid actions within a trajectory."""

import torch


def terminal_returns(rewards: torch.Tensor, mask: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Discount one final reward per trajectory [B] back over valid actions [B,T]."""
    if mask.ndim != 2 or mask.dtype != torch.bool or rewards.shape != mask.shape[:1]:
        raise ValueError("Expected rewards [B] and a boolean mask [B,T]")
    if rewards.device != mask.device or not rewards.is_floating_point():
        raise ValueError("Expected floating rewards on the same device as mask")
    if not 0 <= gamma <= 1 or not torch.isfinite(rewards).all() or not mask.any(dim=1).all():
        raise ValueError("Check gamma, finite rewards and nonempty trajectories")
    remaining = mask.flip(1).cumsum(dim=1).flip(1) - mask.long()
    discounts = torch.pow(rewards.new_tensor(gamma), remaining)
    return (rewards.detach()[:, None] * discounts).masked_fill(~mask, 0)


def leave_one_out(rewards: torch.Tensor) -> torch.Tensor:
    """Mean reward of the other independent samples in the same group [...,G]."""
    if rewards.ndim < 2 or rewards.size(-1) < 2:
        raise ValueError("Leave-one-out needs grouped rewards with G >= 2")
    rewards = rewards.detach()
    return (rewards.sum(dim=-1, keepdim=True) - rewards) / (rewards.size(-1) - 1)


def reinforce_loss(log_probs: torch.Tensor, returns: torch.Tensor, baseline: torch.Tensor,
                   mask: torch.Tensor) -> torch.Tensor:
    """Negative REINFORCE objective. All inputs have shape [B,T]."""
    if log_probs.ndim != 2 or not log_probs.numel():
        raise ValueError("Expected a nonempty batch of log probabilities [B,T]")
    for tensor in (returns, baseline, mask):
        if tensor.shape != log_probs.shape or tensor.device != log_probs.device:
            raise ValueError("All inputs must share shape [B,T] and device")
    if mask.dtype != torch.bool or not mask.any(dim=1).all():
        raise ValueError("Each trajectory must have a valid action in the boolean mask")
    advantage = (returns.detach() - baseline.detach()).masked_fill(~mask, 0)
    scores = log_probs.masked_fill(~mask, 0)
    if not torch.isfinite(scores).all() or not torch.isfinite(advantage).all():
        raise ValueError("Non-finite log probabilities or advantages on valid actions")
    return -(scores * advantage).sum(dim=1).mean()
