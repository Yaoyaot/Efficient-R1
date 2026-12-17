"""Causal scoring of sampled actions, independent of padding direction."""

import math

import torch
from torch import Tensor, nn


def log_distribution(logits: Tensor, temperature: float) -> Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return torch.log_softmax(logits.float() / temperature, dim=-1)


def positions(attention: Tensor) -> Tensor:
    """First visible token has position zero even after left padding."""
    return (attention.long().cumsum(-1) - 1).clamp_min_(0)


def action_log_probs(logits: Tensor, ids: Tensor, actions: Tensor, temperature: float) -> Tensor:
    """Column t scores token t+1. Keep the gradient only for selected predictions."""
    if (logits.ndim != 3 or not logits.is_floating_point() or logits.shape[:2] != ids.shape
            or ids.dtype != torch.long or actions.dtype != torch.bool
            or actions.shape != ids[:, 1:].shape or not actions.any(dim=1).all()
            or not (logits.device == ids.device == actions.device)):
        raise ValueError("Expected logits [B,L,V], int64 ids [B,L] and nonempty bool actions [B,L-1]")
    selected = logits[:, :-1][actions]
    targets = ids[:, 1:][actions]
    scores = log_distribution(selected, temperature).gather(1, targets[:, None]).squeeze(1)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite action log probabilities")
    return scores.new_zeros(actions.shape).masked_scatter(actions, scores)


def validate_scoring_inputs(model: nn.Module, ids: Tensor, attention: Tensor, actions: Tensor) -> None:
    """Actor and critic must see the same valid predictor/action pairs."""
    if (model.training or ids.ndim != 2 or ids.dtype != torch.long or not ids.numel()
            or attention.shape != ids.shape or attention.dtype != torch.bool
            or actions.shape != ids[:, 1:].shape or actions.dtype != torch.bool
            or not (ids.device == attention.device == actions.device)):
        raise ValueError("Expected eval mode, int64 ids and matching boolean masks")
    if (actions & ~(attention[:, :-1] & attention[:, 1:])).any():
        raise ValueError("Both the action and its predictor must be visible")


def score_actions(model: nn.Module, ids: Tensor, attention: Tensor, actions: Tensor,
                  temperature: float) -> Tensor:
    """Use eval mode for all policies. Only callers collecting snapshots disable gradients."""
    validate_scoring_inputs(model, ids, attention, actions)
    output = model(input_ids=ids, attention_mask=attention.long(),
                   position_ids=positions(attention), use_cache=False)
    return action_log_probs(output.logits, ids, actions, temperature)
