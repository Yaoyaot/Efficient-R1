"""Keep one rollout version for all inner updates. Never cache a new-policy graph."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .generate import Samples, generate
from .logprobs import score_actions


def _score(model: nn.Module, batch: Samples, rows: slice) -> Tensor:
    return score_actions(model, batch.input_ids[rows], batch.attention_mask[rows],
                         batch.action_mask[rows], batch.temperature)


@dataclass(frozen=True)
class Rollout:
    batch: Samples
    old_logp: Tensor
    ref_logp: Tensor

    def score_new(self, policy: nn.Module, *, rollout_version: int, rows: slice = slice(None)) -> Tensor:
        """The behavior version stays fixed during the inner optimization epochs."""
        if rollout_version != self.batch.policy_version:
            raise ValueError("Stale rollout version")
        return _score(policy, self.batch, rows)


@torch.no_grad()
def collect(policy: nn.Module, reference: nn.Module, prompts: dict[str, list[int]], *,
            score_batch_size: int, **sampling) -> Rollout:
    if reference.training or any(p.requires_grad for p in reference.parameters()) or policy is reference:
        raise ValueError("Expected a separate frozen eval reference")
    if type(score_batch_size) is not int or score_batch_size <= 0:
        raise ValueError("Invalid scoring microbatch")
    batch = generate(policy, prompts, **sampling)
    # Rescore before any update using the same full-sequence forward as score_new.
    # Keep incremental sampling scores separately to diagnose KV / BF16 discrepancies.
    old, ref = [], []
    for start in range(0, len(batch.input_ids), score_batch_size):
        rows = slice(start, start + score_batch_size)
        old.append(_score(policy, batch, rows))
        ref.append(_score(reference, batch, rows))
    return Rollout(batch, torch.cat(old), torch.cat(ref))
