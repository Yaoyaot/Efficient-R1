"""S3: estimate mixed groups per generated token, with the same draw quotas as S2."""

from bisect import bisect_left
from collections import Counter
from itertools import accumulate
import math
from pathlib import Path
from typing import Sequence

from .budget import GroupReport, Reservation
from .difficulty import DifficultySampler, _digest, mixed_probability


def bds_score(p: float, group_size: int, cost: float, cost_floor: int) -> float:
    """Cost is tokens per answer. The denominator floor is tokens per group."""
    if (type(cost) not in (float, int) or not math.isfinite(cost) or cost <= 0
            or type(cost_floor) is not int or cost_floor < 1):
        raise ValueError("Expected a positive finite answer cost and positive group floor")
    return mixed_probability(p, group_size) / max(group_size * cost, cost_floor)


def _median(histogram: list[int]) -> float:
    """Exact median in O(max_new_tokens) space, independent of the number of rounds."""
    cumulative = list(accumulate(histogram))
    n = cumulative[-1]
    if n == 0:
        return float(len(histogram) - 1)
    lower = bisect_left(cumulative, (n + 1) // 2)
    upper = bisect_left(cumulative, n // 2 + 1)
    return (lower + upper) / 2


class BDSSampler(DifficultySampler):
    """Rank zero tracks costs from verified training samples, including uniform groups."""

    name = "s3"

    def __init__(self, rows: Sequence[dict], path: Path, *, ema_alpha: float, cost_floor: int,
                 resume: dict | None = None, **difficulty):
        if (type(ema_alpha) not in (int, float) or not 0 < ema_alpha <= 1
                or type(cost_floor) is not int or cost_floor < 1):
            raise ValueError("Expected EMA alpha in (0, 1] and a positive integer cost floor")
        self.ema_alpha, self.cost_floor = ema_alpha, cost_floor
        super().__init__(rows, path, resume=resume, **difficulty)
        self._costs: dict[str, float] = {}
        self._histogram = [0] * (self.budget.max_new_tokens + 1)
        if resume is not None:
            state = resume["cost"]
            if (state["ema_alpha"] != ema_alpha or state["cost_floor"] != cost_floor
                    or _digest(dict(cost=state, history=resume["history_sha256"])) != resume["cost_sha256"]):
                raise ValueError("BDS cost settings or checkpoint mismatch")
            costs, counts = state["ema"], state["histogram"]
            if (costs.keys() != self._history.keys()
                    or any(type(c) not in (int, float) or not 1 <= c <= self.budget.max_new_tokens
                           for c in costs.values())
                    or len(counts) != len(self._histogram) or counts[0] != 0
                    or any(type(n) is not int or n < 0 for n in counts)
                    or sum(counts) != self.budget.rounds * self.world_size * self.budget.group_size
                    or sum(i * n for i, n in enumerate(counts)) != self.budget.generated):
                raise ValueError("BDS cost history disagrees with the ledger")
            self._costs = costs.copy()
            self._histogram = counts.copy()
        self._fallback = _median(self._histogram)

    def estimated_cost(self, key: str) -> float:
        if key not in self._bins:
            raise ValueError("Unknown training ID")
        return self._costs.get(key, self._fallback)

    def _score(self, key: str, round_id: int) -> tuple[float, float]:
        p = self.history(key).probability(round_id, self.decay)
        return p, bds_score(p, self.budget.group_size, self.estimated_cost(key), self.cost_floor)

    def charge(self, ticket: Reservation, reports: Sequence[GroupReport]) -> None:
        # The parent validates the whole draw, bills actual lengths and records pre-draw scores.
        super().charge(ticket, reports)
        size = self.budget.group_size
        for report in reports:
            key = report.usage.prompt_id
            previous = self.estimated_cost(key)
            obs = self._observations[key]
            observed = obs["tokens"] / size
            self._costs[key] = previous + self.ema_alpha * (observed - previous)
            obs.update(estimated_cost=previous, observed_cost=observed, ema_cost=self._costs[key],
                       mixed_probability=mixed_probability(obs["p_hat"], size))
            for length in report.usage.lengths:
                self._histogram[length] += 1
        # No rank sees another rank's lengths from the same round when estimating costs.
        self._fallback = _median(self._histogram)

    def coverage(self) -> dict[str, dict[str, int]]:
        """Count distinct sampled training prompts per static bin, including unseen bins."""
        total = Counter(self._bins.values())
        seen = Counter(self._bins[key] for key in self._costs)
        return {key: dict(seen=seen[key], total=count) for key, count in total.items()}

    def state_dict(self) -> dict:
        state = super().state_dict()
        cost = dict(ema_alpha=self.ema_alpha, cost_floor=self.cost_floor,
                    ema=self._costs.copy(), histogram=self._histogram.copy())
        return dict(state, cost=cost, cost_sha256=_digest(dict(cost=cost, history=state["history_sha256"])))
