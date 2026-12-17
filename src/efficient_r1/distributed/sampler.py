"""Synchronized S0–S3 selection. Only compact CPU reports cross rank boundaries."""

from typing import Callable, TypeVar

import torch
import torch.distributed as dist

from ..sampling.budget import GroupReport, Reservation
from ..sampling.difficulty import DifficultySampler
from ..sampling.post_filter import Decision, Draw, PostFilterSampler
from ..sampling.uniform import UniformSampler


T = TypeVar("T")
Sampler = UniformSampler | PostFilterSampler | DifficultySampler


def _command(rank: int, size: int, action: Callable[[], Draw | Decision | None]):
    if size == 1:
        return action()
    message = [None]
    if rank == 0:
        try:
            message[0] = action()
        except Exception as error:
            # Send failure instead of leaving peers blocked waiting for a draw.
            message[0] = f"Sampler controller failed: {type(error).__name__}: {error}"
    dist.broadcast_object_list(message, src=0)
    if isinstance(message[0], str):
        raise RuntimeError(message[0])
    return message[0]


@torch.no_grad()
def select_round(sampler: Sampler | None,
                 generate_group: Callable[[str, int], tuple[GroupReport, T]]) -> tuple[Decision, T | None] | None:
    """All ranks call this before any update. None means stop, a skipped decision costs tokens.

    Only rank zero owns the sampler. Use commit_round after the global step or skip.
    The callback uses the unwrapped frozen behavior policy and must never call collectives.
    """
    rank, size = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)

    def start():
        if sampler is None or sampler.world_size != size:
            raise ValueError("Rank zero requires a sampler matching the process group")
        chosen = sampler.choose()
        if isinstance(chosen, Reservation):
            return Draw(chosen, tuple(range(size)))
        return chosen

    def settle(current, gathered):
        active = [gathered[i] for i in current.ranks]
        if isinstance(sampler, PostFilterSampler):
            return sampler.charge(current, active)
        if isinstance(sampler, UniformSampler):
            sampler.budget.charge_reports(current.ticket, active)
        else:
            sampler.charge(current.ticket, active)
        return Decision("filled", current.ticket.prompt_ids)

    draw = _command(rank, size, start)
    payload = None
    while isinstance(draw, Draw):
        report = None
        if rank in draw.ranks:
            key = draw.ticket.prompt_ids[draw.ranks.index(rank)]
            try:
                report, payload = generate_group(key, draw.ticket.policy_version)
                if not isinstance(report, GroupReport) or payload is None:
                    raise ValueError("Expected one GroupReport and a local rollout")
            except Exception as error:
                if size == 1:
                    raise
                report = f"Sampler rank {rank} failed: {type(error).__name__}: {error}"
        reports = [report]
        if size > 1:
            reports = [None] * size
            dist.all_gather_object(reports, report)
        for item in reports:
            if isinstance(item, str):
                raise RuntimeError(item)
        # Idle ranks keep their successful local rollout and still enter every collective.
        draw = _command(rank, size, lambda: settle(draw, reports))
        if isinstance(draw, Draw) and rank in draw.ranks:
            payload = None
    if draw is None:
        return None
    return draw, None if draw.skipped else payload


def commit_round(sampler: Sampler | None, *, policy_steps: int) -> dict | None:
    """All workers agree on completed updates before rank zero publishes the ledger row."""
    rank, size = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    steps = [policy_steps]
    if size > 1:
        steps = [None] * size
        dist.all_gather_object(steps, policy_steps)
    if any(type(n) is not int or n != steps[0] for n in steps):
        raise ValueError("Ranks disagree on completed policy steps")
    row = None

    def commit():
        nonlocal row
        if sampler is None or sampler.world_size != size:
            raise ValueError("Rank zero requires a sampler matching the process group")
        row = sampler.update(policy_steps=policy_steps)

    _command(rank, size, commit)
    return row
