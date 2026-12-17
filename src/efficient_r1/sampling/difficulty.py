"""S2 selects training prompts by the estimated probability of a mixed R0 group."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Sequence

from .budget import GroupReport, Reservation
from .uniform import _UniformBase


def mixed_probability(p: float, group_size: int) -> float:
    """Plug-in estimate assuming conditionally independent Bernoulli answers."""
    if not 0 <= p <= 1 or type(group_size) is not int or group_size < 2:
        raise ValueError("Expected a probability in [0, 1] and G >= 2")
    return 1 - (p ** group_size + (1 - p) ** group_size)


@dataclass(frozen=True)
class History:
    """Masses as of the last observation. Querying a candidate never ages it twice."""

    success_mass: float = 0.
    trial_mass: float = 0.
    last_seen_round: int = 0
    last_seen_policy_version: int = -1

    def masses(self, round_id: int, decay: float) -> tuple[float, float]:
        if type(round_id) is not int or round_id < self.last_seen_round or not 0 < decay <= 1:
            raise ValueError("Invalid round or decay")
        factor = decay ** (round_id - self.last_seen_round)
        return self.success_mass * factor, self.trial_mass * factor

    def probability(self, round_id: int, decay: float) -> float:
        successes, trials = self.masses(round_id, decay)
        return (successes + 1) / (trials + 2)

    def observe(self, round_id: int, version: int, k: int, size: int, decay: float) -> "History":
        if (type(k) is not int or type(size) is not int or size < 2 or not 0 <= k <= size
                or type(version) is not int or version < 0 or version < self.last_seen_policy_version
                or round_id <= self.last_seen_round):
            raise ValueError("Invalid outcome, stale policy or duplicate round")
        successes, trials = self.masses(round_id, decay)
        return History(successes + k, trials + size, round_id, version)


def _quota_cycle(weights: dict[str, int]) -> tuple[str, ...]:
    """Smooth weighted round robin over prompt slots, including single-rank rounds."""
    if any(type(x) is not int or x < 0 for x in weights.values()) or sum(weights.values()) != 100:
        raise ValueError("Sampling percentages must be nonnegative integers summing to 100")
    credits = dict.fromkeys(weights, 0)
    cycle = []
    for _ in range(100):
        for mode, weight in weights.items():
            credits[mode] += weight
        chosen = max(credits, key=credits.get)
        credits[chosen] -= 100
        cycle.append(chosen)
    return tuple(cycle)


def _digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


class DifficultySampler(_UniformBase):
    """Rank zero draws without replacement and learns from every verified training group."""

    name = "s2"

    def __init__(self, rows: Sequence[dict], path: Path, *, seed: int, world_size: int,
                 limit: int, group_size: int, max_new_tokens: int, policy_epochs: int,
                 decay: float, warmup_rounds: int, candidate_pool_size: int,
                 exploit_percent: int, explore_percent: int, reprobe_percent: int,
                 resume: dict | None = None):
        if (type(decay) not in (int, float) or not 0 < decay <= 1
                or type(warmup_rounds) is not int or warmup_rounds < 0
                or type(candidate_pool_size) is not int or candidate_pool_size < world_size):
            raise ValueError("Invalid decay, warmup or candidate pool size")
        weights = dict(exploit=exploit_percent, explore=explore_percent, reprobe=reprobe_percent)
        self._cycle = _quota_cycle(weights)
        self.decay, self.warmup_rounds, self.pool_size = decay, warmup_rounds, candidate_pool_size
        self._bins = {row["id"]: row["difficulty_bin"] for row in rows}
        self._settings = dict(decay=decay, warmup_rounds=warmup_rounds,
                              candidate_pool_size=candidate_pool_size, **weights,
                              bins_sha256=_digest(self._bins))
        super().__init__(rows, path, seed=seed, world_size=world_size, limit=limit,
                         group_size=group_size, max_new_tokens=max_new_tokens,
                         policy_epochs=policy_epochs, resume=resume)
        self._history: dict[str, History] = {}
        self._modes: tuple[str, ...] = ()
        self._observations: dict[str, dict] = {}
        if resume is not None:
            if resume.get("difficulty") != self._settings:
                raise ValueError("Difficulty settings or static bins changed")
            saved = resume["history"]
            if _digest(dict(history=saved, budget=resume["budget"])) != resume["history_sha256"]:
                raise ValueError("History and budget checkpoint mismatch")
            for key, item in saved.items():
                h = History(**item)
                if (key not in self._bins or not math.isfinite(h.trial_mass)
                        or not 0 <= h.success_mass <= h.trial_mass or h.trial_mass < group_size
                        or not 1 <= h.last_seen_round <= self.budget.rounds
                        or h.last_seen_policy_version != (h.last_seen_round - 1) * policy_epochs):
                    raise ValueError("Invalid training history in checkpoint")
                self._history[key] = h

    def history(self, key: str) -> History:
        if key not in self._bins:
            raise ValueError("Unknown training ID")
        return self._history.get(key, History())

    def _score(self, key: str, round_id: int) -> tuple[float, float]:
        p = self.history(key).probability(round_id, self.decay)
        return p, mixed_probability(p, self.budget.group_size)

    def choose(self) -> Reservation | None:
        if not self.budget.at_boundary:
            raise RuntimeError("Finish the previous round before drawing again")
        if not self.budget.can_reserve(self.world_size):
            return None
        round_id = self.budget.rounds + 1
        if round_id <= self.warmup_rounds:
            self._modes = ("warmup",) * self.world_size
            return self._first_draw()

        # A round-local stream and an absolute slot cursor make restart deterministic.
        rng = random.Random(f"difficulty:{self.seed}:{round_id}")
        pool = rng.sample(self.ids, min(self.pool_size, len(self.ids)))
        offset = (round_id - 1 - self.warmup_rounds) * self.world_size
        modes = [self._cycle[(offset + i) % len(self._cycle)] for i in range(self.world_size)]
        # Reserve the oldest first. The uniform pool order breaks ties without ID bias.
        picks = []
        for mode in ("reprobe", "explore", "exploit"):
            for _ in range(modes.count(mode)):
                if mode == "reprobe":
                    key = min(pool, key=lambda i: self.history(i).last_seen_round)
                elif mode == "explore":
                    key = rng.choice(pool)
                else:
                    scores = [self._score(i, round_id)[1] for i in pool]
                    key = rng.choices(pool, weights=scores, k=1)[0]
                picks.append((key, mode))
                pool.remove(key)
        rng.shuffle(picks)
        self._modes = tuple(mode for _, mode in picks)
        return self.budget.reserve([key for key, _ in picks])

    def charge(self, ticket: Reservation, reports: Sequence[GroupReport]) -> None:
        """All groups count, even when every answer is correct or every answer is wrong."""
        self.budget.charge_reports(ticket, reports)
        size = self.budget.group_size
        for rank, report in enumerate(reports):
            key = report.usage.prompt_id
            previous = self.history(key)
            p, score = self._score(key, ticket.round_id)
            k = sum(report.correctness)
            gap = ticket.round_id - previous.last_seen_round if previous.last_seen_round else None
            self._observations[key] = dict(rank=rank, mode=self._modes[rank], static_bin=self._bins[key],
                                           p_hat=p, score=score, gap=gap, correct=k, trials=size,
                                           tokens=sum(report.usage.lengths))
            self._history[key] = previous.observe(ticket.round_id, ticket.policy_version, k, size, self.decay)

    def update(self, *, policy_steps: int) -> dict:
        groups = self._observations
        mixed = sum(0 < g["correct"] < g["trials"] for g in groups.values())
        stats = dict(method=self.name, drawn=len(groups), accepted=len(groups), rejected=0,
                     mixed=mixed, groups=groups)
        row = self.budget.finish(policy_steps=policy_steps, sampler_stats=stats)
        self._observations = {}
        self._modes = ()
        return row

    def state_dict(self) -> dict:
        state = super().state_dict()
        history = {key: asdict(h) for key, h in self._history.items()}
        return dict(state, difficulty=self._settings.copy(), history=history,
                    history_sha256=_digest(dict(history=history, budget=state["budget"])))
