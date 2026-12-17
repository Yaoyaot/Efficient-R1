"""Normalize one complete accumulation window before DDP averages its gradients."""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass(frozen=True)
class Window:
    world_size: int
    denominator: int
    valid_tokens: int


def window(policy: torch.nn.Module, mask: torch.Tensor, reduction: str) -> Window:
    """Count once, including zero-advantage groups. Never reduce a differentiable loss."""
    if reduction not in ("sequence", "token") or mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("Expected a boolean action mask and sequence or token reduction")
    counts = torch.stack((mask.new_tensor(len(mask), dtype=torch.long), mask.sum()))
    size = 1
    if isinstance(policy, DDP):
        size = dist.get_world_size(policy.process_group)
        dist.all_reduce(counts, group=policy.process_group)
    sequences, tokens = counts.tolist()
    if not sequences or not tokens:
        raise ValueError("Empty global update window")
    return Window(size, sequences if reduction == "sequence" else tokens, tokens)


def sync_context(policy: torch.nn.Module, *, last: bool):
    # DDP decides whether to synchronize during forward. Include backward in this scope.
    if isinstance(policy, DDP) and not last:
        return policy.no_sync()
    return nullcontext()


def logged_loss(policy: torch.nn.Module, scaled_local_loss: float) -> float:
    if not isinstance(policy, DDP):
        return scaled_local_loss
    value = torch.tensor(scaled_local_loss, device=next(policy.parameters()).device, dtype=torch.float64)
    dist.all_reduce(value, group=policy.process_group)
    return value.item() / dist.get_world_size(policy.process_group)
