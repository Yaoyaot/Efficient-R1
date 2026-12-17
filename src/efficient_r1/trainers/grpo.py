"""One optimizer step on a complete frozen rollout, scored in microbatches."""

from collections import defaultdict

import torch
from torch import Tensor, nn

from ..algorithms.grpo import grpo_loss
from ..distributed.reduce import logged_loss, sync_context, window
from ..rollout.buffer import Rollout


def update(policy: nn.Module, optimizer: torch.optim.Optimizer, rollout: Rollout,
           advantages: Tensor, *, rollout_version: int, train: dict, loss: dict,
           baseline_loss=None) -> dict:
    batch = rollout.batch
    size = len(batch.input_ids)
    micro = train["microbatch_size"]
    params = [p for p in policy.parameters() if p.requires_grad]
    if not params or any(p.dtype != torch.float32 for p in params):
        raise ValueError("Expected trainable FP32 adapter parameters")
    if micro < 1 or advantages.shape != (size,) or advantages.requires_grad:
        raise ValueError("Expected a positive microbatch size and fixed advantages [B]")
    tokens = int(batch.action_mask.sum())
    local_count = size if loss["reduction"] == "sequence" else tokens
    global_window = window(policy, batch.action_mask, loss["reduction"])
    optimizer.zero_grad(set_to_none=True)
    stats = defaultdict(float)
    stats["ratio_min"] = float("inf")
    total = 0.0
    counted = 0
    for start in range(0, size, micro):
        rows = slice(start, start + micro)
        with sync_context(policy, last=start + micro >= size):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.input_ids.is_cuda):
                new = rollout.score_new(policy, rollout_version=rollout_version, rows=rows)
            result = grpo_loss(new, rollout.old_logp[rows], rollout.ref_logp[rows],
                               advantages[rows], batch.action_mask[rows], **loss)
            numerator = result.numerator
            if baseline_loss is not None:
                # Only used by the independent E3 entry point, on identical action scores.
                mean = baseline_loss(rollout, rows, new, advantages[rows])
                torch.testing.assert_close(mean.detach(), result.mean().detach(), atol=1e-6, rtol=1e-5)
                numerator = mean * result.denominator
            part = global_window.world_size * numerator / global_window.denominator
            part.backward()
        total += part.detach().item()
        counted += result.denominator
        for name, value in result.diagnostics.items():
            if name == "ratio_min":
                stats[name] = min(stats[name], value)
            elif name == "ratio_max":
                stats[name] = max(stats[name], value)
            else:
                stats[name] += value * result.valid_tokens / tokens
    if counted != local_count or any(p.grad is None for p in params):
        raise RuntimeError("Incomplete GRPO window or missing adapter gradient")
    norm = nn.utils.clip_grad_norm_(params, train["max_grad_norm"], error_if_nonfinite=True)
    with torch.no_grad():
        before = nn.utils.parameters_to_vector(params)
        optimizer.step()
        delta = (nn.utils.parameters_to_vector(params) - before).norm()
        if not torch.isfinite(delta):
            raise FloatingPointError("Non-finite adapter update")
    return dict(stats, loss=logged_loss(policy, total), denominator=global_window.denominator,
                global_valid_tokens=global_window.valid_tokens, valid_tokens=tokens,
                grad_norm=norm.item(), adapter_delta_l2=delta.item())
