"""Assistant-only next-token objective. Pass unshifted labels and raw model logits."""

import torch
import torch.nn.functional as F

from ..data.sft import IGNORE_INDEX


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross entropy over supervised tokens in this batch, including reply EOS."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2] or not labels.numel() or not logits.size(-1):
        raise ValueError("Expected nonempty logits [B,L,V] and matching labels [B,L]")
    if not logits.is_floating_point() or labels.dtype != torch.long or labels.device != logits.device:
        raise ValueError("Expected floating logits and int64 labels on the same device")
    targets = labels[:, 1:]
    active = targets != IGNORE_INDEX
    if (labels[:, 0] != IGNORE_INDEX).any() or not active.any(dim=1).all():
        raise ValueError("Each example must start masked and have a next-token target")
    # Position t predicts token t+1. Gather before converting the large vocabulary to FP32.
    selected = logits[:, :-1, :][active].float()
    loss = F.cross_entropy(selected, targets[active], reduction="mean")
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite SFT loss")
    return loss
