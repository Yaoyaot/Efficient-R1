"""Uniform training draws shared by the S0 and S1 baselines."""

import hashlib
import json
from pathlib import Path
import random
from typing import Sequence

from .budget import GroupUsage, Reservation, TokenBudget


class _UniformBase:
    """Rank zero owns the ordered population, round cursor and global ledger."""

    name: str

    def __init__(self, rows: Sequence[dict], path: Path, *, seed: int, world_size: int,
                 limit: int, group_size: int, max_new_tokens: int, policy_epochs: int,
                 resume: dict | None = None):
        if (type(seed) is not int or not 0 <= seed < 2**32
                or type(world_size) is not int or not 1 <= world_size <= len(rows)):
            raise ValueError("Invalid seed or insufficient prompts for all ranks")
        self.ids = tuple(row["id"] for row in rows)
        if (any(row["split"] != "train" or row["task"] != rows[0]["task"] for row in rows)
                or any(not isinstance(key, str) or not key.strip() for key in self.ids)
                or len(set(self.ids)) != len(self.ids)):
            raise ValueError("Expected unique training IDs from one task")
        self.seed, self.world_size = seed, world_size
        self._identity = dict(sampler=self.name, seed=seed, world_size=world_size, task=rows[0]["task"],
                              ids_sha256=hashlib.sha256(json.dumps(self.ids).encode()).hexdigest())
        if resume is not None and resume["identity"] != self._identity:
            raise ValueError("Sampler identity or ordered training IDs changed")
        self.budget = TokenBudget(path, limit=limit, group_size=group_size,
                                  max_new_tokens=max_new_tokens, policy_epochs=policy_epochs,
                                  resume=None if resume is None else resume["budget"])

    def _first_draw(self) -> Reservation | None:
        """Return IDs in rank order, or stop globally before consuming a draw."""
        if not self.budget.at_boundary:
            raise RuntimeError("Finish the previous round before drawing again")
        if not self.budget.can_reserve(self.world_size):
            return None
        # Stateless per-round stream: a restart needs only the seed and completed rounds.
        rng = random.Random(f"s0:{self.seed}:{self.budget.rounds + 1}")
        return self.budget.reserve(rng.sample(self.ids, self.world_size))

    def state_dict(self) -> dict:
        return dict(identity=self._identity.copy(), budget=self.budget.state_dict())


class UniformSampler(_UniformBase):
    """S0 accepts even all-wrong/all-correct groups."""

    name = "s0"

    def choose(self) -> Reservation | None:
        return self._first_draw()

    def charge(self, ticket: Reservation, groups: Sequence[GroupUsage]) -> None:
        self.budget.charge(ticket, groups)

    def update(self, *, policy_steps: int) -> dict:
        """Only completed steps count."""
        return self.budget.finish(policy_steps=policy_steps)
