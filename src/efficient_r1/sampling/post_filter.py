"""S1: retain mixed binary-reward groups and refill only missing ranks."""

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Sequence

from .budget import GroupReport, Reservation
from .uniform import _UniformBase


@dataclass(frozen=True)
class Draw:
    ticket: Reservation
    ranks: tuple[int, ...]  # One complete prompt per active rank, in ticket order.


@dataclass(frozen=True)
class Decision:
    reason: str
    accepted_ids: tuple[str, ...]  # Either one per rank in rank order, or none.

    @property
    def skipped(self) -> bool:
        return not self.accepted_ids


class PostFilterSampler(_UniformBase):
    """Rank-zero controller. No optimizer step until all ranks have a final decision."""

    name = "s1"

    def __init__(self, rows: Sequence[dict], path: Path, *, seed: int, world_size: int,
                 limit: int, group_size: int, max_new_tokens: int, policy_epochs: int,
                 extra_group_multiplier: int, resume: dict | None = None):
        if type(extra_group_multiplier) is not int or not 0 <= extra_group_multiplier <= 3:
            raise ValueError("Expected an integer extra group multiplier from 0 to 3")
        if resume is not None and resume.get("extra_group_multiplier") != extra_group_multiplier:
            raise ValueError("S1 retry configuration changed")
        super().__init__(rows, path, seed=seed, world_size=world_size, limit=limit,
                         group_size=group_size, max_new_tokens=max_new_tokens,
                         policy_epochs=policy_epochs, resume=resume)
        self.multiplier = extra_group_multiplier
        self._draw: Draw | None = None
        self._decision: Decision | None = None
        self._mixed: dict[int, str] = {}
        self._observations: dict[str, dict] = {}

    def choose(self) -> Draw | None:
        ticket = self._first_draw()
        if ticket is None:
            return None
        self._draw = Draw(ticket, tuple(range(self.world_size)))
        return self._draw

    def charge(self, draw: Draw, reports: Sequence[GroupReport]) -> Draw | Decision:
        """Validate one complete global attempt, charge it, then decide whether to refill."""
        if self._draw is None or draw != self._draw:
            raise ValueError("Stale or already settled S1 draw")
        size = self.budget.group_size
        self.budget.charge_reports(draw.ticket, reports)
        for rank, report in zip(draw.ranks, reports, strict=True):
            key = report.usage.prompt_id
            k = sum(report.correctness)
            # Keep every observation, including failures, before deciding acceptance.
            self._observations[key] = dict(rank=rank, attempt=draw.ticket.attempt,
                                           correct=k, trials=size, tokens=sum(report.usage.lengths))
            if 0 < k < size:
                self._mixed[rank] = key

        missing = tuple(i for i in range(self.world_size) if i not in self._mixed)
        # Every missing rank needs at least one more group. A smaller draw cannot fill the round.
        needed = len(missing)
        drawn = len(self._observations)
        if not missing:
            reason = "filled"
        elif drawn + needed > (1 + self.multiplier) * self.world_size:
            reason = "retry_limit"
        elif not self.budget.can_reserve(needed):
            reason = "budget"
        elif drawn + needed > len(self.ids):
            reason = "pool_exhausted"
        else:
            remaining = [key for key in self.ids if key not in self._observations]
            rng = random.Random(f"s1:{self.seed}:{draw.ticket.round_id}:{draw.ticket.attempt}")
            ticket = self.budget.reserve(rng.sample(remaining, needed))
            self._draw = Draw(ticket, missing)
            return self._draw

        self._draw = None
        ids = () if missing else tuple(self._mixed[i] for i in range(self.world_size))
        self._decision = Decision(reason, ids)
        return self._decision

    def update(self, *, policy_steps: int) -> dict:
        """Commit after all epochs or a synchronized skip. Never train a partial batch."""
        decision = self._decision
        if decision is None:
            raise RuntimeError("A final global S1 decision is required before updating")
        groups = self._observations
        for key, obs in groups.items():
            if obs["correct"] == 0:
                obs["result"] = "all_wrong"
            elif obs["correct"] == obs["trials"]:
                obs["result"] = "all_correct"
            else:
                obs["result"] = "accepted" if key in decision.accepted_ids else "unpaired"
        stats = dict(method=self.name, stop_reason=decision.reason, drawn=len(groups),
                     extra_groups=len(groups) - self.world_size, mixed=len(self._mixed),
                     rejected=len(groups) - len(self._mixed), accepted=len(decision.accepted_ids),
                     unpaired=len(self._mixed) - len(decision.accepted_ids), groups=groups)
        row = self.budget.finish(policy_steps=policy_steps, accepted_ids=decision.accepted_ids,
                                 sampler_stats=stats)
        self._decision = None
        self._mixed.clear()
        self._observations = {}
        return row

    def state_dict(self) -> dict:
        return dict(super().state_dict(), extra_group_multiplier=self.multiplier)
