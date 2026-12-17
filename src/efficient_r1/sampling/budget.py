"""Rank-zero accounting for complete groups under a hard generation limit."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from ..rollout.generate import Samples


@dataclass(frozen=True)
class GroupUsage:
    prompt_id: str
    policy_version: int
    lengths: tuple[int, ...]
    finish_reasons: tuple[str, ...]

    @classmethod
    def from_samples(cls, batch: "Samples") -> list["GroupUsage"]:
        """Transfer only action counts from the device. The real EOS is an action."""
        import torch

        mask, lengths = batch.action_mask, batch.lengths
        size = batch.group_size
        count = len(batch.prompt_ids) * size
        if (mask.ndim != 2 or mask.dtype != torch.bool or mask.shape[0] != count
                or lengths.dtype != torch.long or lengths.device != mask.device
                or len(batch.finish_reasons) != count or not torch.equal(mask.sum(1), lengths)):
            raise ValueError("Action mask, completion lengths and group layout disagree")
        rows = lengths.reshape(len(batch.prompt_ids), size).tolist()
        return [cls(key, batch.policy_version, tuple(rows[i]),
                    batch.finish_reasons[i * size:(i + 1) * size])
                for i, key in enumerate(batch.prompt_ids)]


@dataclass(frozen=True)
class GroupReport:
    usage: GroupUsage
    correctness: tuple[bool, ...]


@dataclass(frozen=True)
class Reservation:
    round_id: int
    attempt: int
    policy_version: int
    prompt_ids: tuple[str, ...]
    max_tokens: int


class TokenBudget:
    """One writer, one outstanding global draw, possibly several draws per round."""

    def __init__(self, path: Path, *, limit: int, group_size: int, max_new_tokens: int,
                 policy_epochs: int, resume: dict | None = None):
        settings = dict(limit=limit, group_size=group_size, max_new_tokens=max_new_tokens,
                        policy_epochs=policy_epochs)
        if any(type(x) is not int or x < 1 for x in settings.values()) or group_size < 2:
            raise ValueError("Expected positive integer settings and G >= 2")
        self.path = path
        self._inflight = path.with_name(path.name + ".pending")
        if self._inflight.exists():
            raise ValueError("Unsettled generation round; preserve the run for reconciliation")
        self.limit, self.group_size = limit, group_size
        self.max_new_tokens, self.policy_epochs = max_new_tokens, policy_epochs
        self._settings = settings
        self._pending: Reservation | None = None
        self._groups: dict[str, int] = {}
        self._attempts: list[dict] = []
        self._digest = hashlib.sha256()
        self._size = 0
        self.rounds = self.policy_steps = self.generated = self.accepted = 0
        if resume is None:
            path.touch(exist_ok=False)
        else:
            self._restore(resume)

    @property
    def remaining(self) -> int:
        """Unspent and unreserved tokens. Unused reservation is released on charge."""
        return self.limit - self.generated - (self._pending.max_tokens if self._pending else 0)

    @property
    def at_boundary(self) -> bool:
        return self._pending is None and not self._groups

    def can_reserve(self, groups: int) -> bool:
        if type(groups) is not int or groups < 1:
            raise ValueError("Expected a positive global group count")
        return self._pending is None and groups * self.group_size * self.max_new_tokens <= self.remaining

    def reserve(self, prompt_ids: Sequence[str]) -> Reservation:
        """Call before generation. A retry is another draw under the same policy."""
        ids = tuple(prompt_ids)
        if self._pending is not None:
            raise RuntimeError("Charge the outstanding draw first")
        if (isinstance(prompt_ids, str) or not ids or any(not isinstance(i, str) or not i.strip() for i in ids)
                or len(set(ids)) != len(ids) or self._groups.keys() & set(ids)):
            raise ValueError("Expected distinct prompt IDs within a round")
        if not self.can_reserve(len(ids)):
            raise ValueError("Insufficient budget for the complete global draw")
        ticket = Reservation(self.rounds + 1, len(self._attempts) + 1, self.policy_steps,
                             ids, len(ids) * self.group_size * self.max_new_tokens)
        # Until the round closes even a crash before the first charge must block replay.
        if not self._attempts:
            with self._inflight.open("x", encoding="utf-8") as stream:
                json.dump(asdict(ticket), stream)
        self._pending = ticket
        return ticket

    def charge_reports(self, ticket: Reservation, reports: Sequence[GroupReport]) -> None:
        """Validate all verifier outputs before recording a global draw."""
        if (len(reports) != len(ticket.prompt_ids)
                or any(len(r.correctness) != self.group_size or any(type(x) is not bool for x in r.correctness)
                       for r in reports)):
            raise ValueError("Expected one boolean correctness vector [G] per active rank")
        self.charge(ticket, [r.usage for r in reports])

    def charge(self, ticket: Reservation, groups: Sequence[GroupUsage]) -> None:
        """Charge all generated answers before acceptance decisions or optimization."""
        if self._pending is None or ticket != self._pending:
            raise ValueError("Stale or already charged reservation")
        if tuple(g.prompt_id for g in groups) != ticket.prompt_ids:
            raise ValueError("Missing, duplicate or out-of-order group")
        for g in groups:
            if (type(g.policy_version) is not int or g.policy_version != ticket.policy_version
                    or len(g.lengths) != self.group_size or len(g.finish_reasons) != self.group_size):
                raise ValueError("Wrong behavior policy or incomplete group")
            for n, reason in zip(g.lengths, g.finish_reasons, strict=True):
                if (type(n) is not int or not 1 <= n <= self.max_new_tokens
                        or reason not in ("eos", "length")
                        or (reason == "length" and n != self.max_new_tokens)):
                    raise ValueError("Invalid generated length or finish reason")
        costs = {g.prompt_id: sum(g.lengths) for g in groups}
        cost = sum(costs.values())
        self._attempts.append(dict(attempt=ticket.attempt, reserved=ticket.max_tokens,
                                   generated=cost, groups=[asdict(g) for g in groups]))
        self._groups.update(costs)
        self.generated += cost
        self._pending = None

    def finish(self, *, policy_steps: int, accepted_ids: Sequence[str] | None = None,
               sampler_stats: dict | None = None) -> dict:
        """Commit one complete round after updates. Pass [] for a global skip."""
        if self._pending is not None or not self._groups:
            raise RuntimeError("Finish requires charged draws and no open reservation")
        ids = tuple(self._groups if accepted_ids is None else accepted_ids)
        if (isinstance(accepted_ids, str) or len(set(ids)) != len(ids)
                or not set(ids).issubset(self._groups)):
            raise ValueError("Accepted IDs must be a unique subset of charged groups")
        if type(policy_steps) is not int or policy_steps != (self.policy_epochs if ids else 0):
            raise ValueError("Expected all policy epochs for accepted groups, zero for a skip")
        accepted = sum(self._groups[key] for key in ids)
        cost = sum(a["generated"] for a in self._attempts)
        row = dict(round=self.rounds + 1, rollout_version=self.policy_steps,
                   attempts=self._attempts, accepted_ids=ids, generated=cost,
                   accepted=accepted, discarded=cost - accepted, skipped=not ids,
                   policy_step=self.policy_steps + policy_steps,
                   budget_generated_tokens=self.generated, remaining=self.remaining,
                   accepted_tokens=self.accepted + accepted,
                   train_tokens=(self.accepted + accepted) * self.policy_epochs)
        if sampler_stats is not None:
            row["sampler_stats"] = sampler_stats
        data = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
        with self.path.open("r+b") as stream:
            stream.seek(0, 2)
            if stream.tell() != self._size:
                raise ValueError("Ledger changed since the last boundary")
            stream.write(data)
        self._inflight.unlink()
        self._digest.update(data)
        self._size += len(data)
        self.rounds += 1
        self.policy_steps += policy_steps
        self.accepted += accepted
        self._groups.clear()
        self._attempts = []
        return row

    def state_dict(self) -> dict:
        if not self.at_boundary:
            raise RuntimeError("Checkpoint only at a completed round boundary")
        return dict(settings=self._settings.copy(), rounds=self.rounds, policy_step=self.policy_steps,
                    budget_generated_tokens=self.generated, accepted_tokens=self.accepted,
                    ledger_sha256=self._digest.hexdigest())

    def _restore(self, state: dict) -> None:
        # The training checkpoint owns the digest. Never truncate an uncommitted suffix.
        last = None
        with self.path.open("rb") as stream:
            for last in stream:
                self._digest.update(last)
                self._size += len(last)
                self.rounds += 1
        if self._digest.hexdigest() != state["ledger_sha256"]:
            raise ValueError("Ledger hash mismatch or uncommitted work")
        if last is not None:
            row = json.loads(last)
            if row["round"] != self.rounds:
                raise ValueError("Inconsistent round cursor")
            self.policy_steps = row["policy_step"]
            self.generated = row["budget_generated_tokens"]
            self.accepted = row["accepted_tokens"]
        if self.state_dict() != state:
            raise ValueError("Budget settings or checkpoint counters disagree")
