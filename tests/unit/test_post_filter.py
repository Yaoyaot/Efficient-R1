"""Exact S1 budgets, global decisions and two real CPU workers."""

from datetime import timedelta
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from efficient_r1.distributed.post_filter import select_round
from efficient_r1.sampling.budget import GroupUsage
from efficient_r1.sampling.post_filter import Decision, Draw, GroupReport, PostFilterSampler
from efficient_r1.sampling.uniform import UniformSampler
from efficient_r1.utils.config import read_yaml_mapping


OPTIONS = read_yaml_mapping(Path("configs/post_filter.yaml"))
BASE = dict(seed=42, world_size=2, limit=512, group_size=4, max_new_tokens=4, policy_epochs=2)
ROWS = [dict(id=str(i), task="countdown", split="train") for i in range(32)]


def controller(path, *, rows=ROWS, **options):
    return PostFilterSampler(rows, path, **{**BASE, **OPTIONS, **options})


def report(key, version, k, lengths=(1, 1, 1, 1)):
    reasons = tuple("length" if n == 4 else "eos" for n in lengths)
    usage = GroupUsage(key, version, lengths, reasons)
    return GroupReport(usage, tuple(i < k for i in range(4)))


def observe(s1, draw, counts):
    return s1.charge(draw, [report(key, draw.ticket.policy_version, k)
                            for key, k in zip(draw.ticket.prompt_ids, counts, strict=True)])


def test_refill_only_missing_rank_and_bill_rejected_tokens(tmp_path):
    s1 = controller(tmp_path / "ledger")
    first = s1.choose()
    assert first.ticket == UniformSampler(ROWS, tmp_path / "s0", **BASE).choose()
    a, b = first.ticket.prompt_ids
    refill = s1.charge(first, [report(a, 0, 2, (3, 3, 3, 3)), report(b, 0, 0, (1, 2, 3, 4))])
    assert refill.ranks == (1,) and refill.ticket.policy_version == 0
    assert s1.budget.generated == 22
    with pytest.raises(RuntimeError, match="decision"):
        s1.update(policy_steps=2)
    with pytest.raises(RuntimeError, match="boundary"):
        s1.state_dict()
    with pytest.raises(ValueError, match="Stale"):
        observe(s1, first, (2, 0))
    (c,) = refill.ticket.prompt_ids
    assert c not in (a, b)
    decision = s1.charge(refill, [report(c, 0, 1, (3, 3, 4, 4))])
    assert decision == Decision("filled", (a, c))
    row = s1.update(policy_steps=2)
    assert row["generated"] == 36 and row["accepted"] == 26 and row["discarded"] == 10
    assert row["train_tokens"] == 52 and row["policy_step"] == 2
    stats = json.loads((tmp_path / "ledger").read_bytes())["sampler_stats"]
    assert stats["rejected"] == 1 and stats["extra_groups"] == 1 and stats["mixed"] == 2
    assert stats["groups"][b] == dict(rank=1, attempt=1, correct=0, trials=4, tokens=10,
                                       result="all_wrong")
    assert stats["groups"][c]["attempt"] == 2 and stats["groups"][a]["correct"] == 2
    with pytest.raises(RuntimeError, match="decision"):
        s1.update(policy_steps=2)


def test_all_rejected_cap_counts_groups_not_updates(tmp_path):
    s1 = controller(tmp_path / "ledger")
    draw = s1.choose()
    seen = []
    for attempt in range(1, 5):
        assert draw.ticket.attempt == attempt and draw.ranks == (0, 1)
        seen.extend(draw.ticket.prompt_ids)
        draw = observe(s1, draw, (0, 4))
    assert draw == Decision("retry_limit", ()) and len(set(seen)) == 8
    with pytest.raises(ValueError, match="zero"):
        s1.update(policy_steps=2)
    row = s1.update(policy_steps=0)
    assert row["skipped"] and row["discarded"] == row["generated"] == 32
    assert row["policy_step"] == row["train_tokens"] == 0
    stats = row["sampler_stats"]
    assert stats["rejected"] == 8 and stats["extra_groups"] == 6
    assert sum(g["result"] == "all_correct" for g in stats["groups"].values()) == 4
    next_draw = s1.choose()
    assert next_draw.ticket.round_id == 2 and next_draw.ticket.policy_version == 0


def test_global_extra_quota_can_be_spent_on_one_missing_rank(tmp_path):
    s1 = controller(tmp_path / "ledger", extra_group_multiplier=1)
    first = s1.choose()
    second = observe(s1, first, (0, 1))
    third = observe(s1, second, (4,))
    assert second.ranks == third.ranks == (0,)
    decision = observe(s1, third, (3,))
    assert decision.accepted_ids == (third.ticket.prompt_ids[0], first.ticket.prompt_ids[1])
    assert s1.update(policy_steps=2)["sampler_stats"]["extra_groups"] == 2


@pytest.mark.parametrize("options,reason", [
    (dict(limit=32), "budget"),
    (dict(extra_group_multiplier=0), "retry_limit"),
    (dict(rows=ROWS[:2]), "pool_exhausted"),
])
def test_global_skip_charges_even_unpaired_mixed_groups(tmp_path, options, reason):
    s1 = controller(tmp_path / "ledger", **options)
    draw = s1.choose()
    a, b = draw.ticket.prompt_ids
    decision = s1.charge(draw, [report(a, 0, 3, (4, 4, 4, 4)), report(b, 0, 4)])
    assert decision == Decision(reason, ())
    row = s1.update(policy_steps=0)
    assert row["generated"] == row["discarded"] == 20 and row["accepted"] == 0
    assert row["sampler_stats"]["groups"][a]["result"] == "unpaired"
    assert row["sampler_stats"]["unpaired"] == 1 and row["sampler_stats"]["rejected"] == 1
    if reason == "budget":
        assert row["remaining"] == 12 and s1.choose() is None


def test_bad_reports_or_policy_change_cannot_mix_rollouts(tmp_path):
    s1 = controller(tmp_path / "ledger")
    draw = s1.choose()
    a, b = draw.ticket.prompt_ids
    valid = report(a, 0, 1)
    for bad in (report(b, 1, 1), report(a, 0, 1), GroupReport(report(b, 0, 1).usage, (True,)),
                GroupReport(report(b, 0, 1).usage, (True, False, 0, 1))):
        with pytest.raises(ValueError):
            s1.charge(draw, [valid, bad])
        assert s1.budget.generated == 0
    retry = observe(s1, draw, (0, 0))
    with pytest.raises(ValueError, match="policy"):
        s1.charge(retry, [report(key, 1, 1) for key in retry.ticket.prompt_ids])
    assert s1.budget.generated == 8


def test_resume_after_skip_matches_continuous_and_rejects_changed_cap(tmp_path):
    for restart in (False, True):
        path = tmp_path / str(restart)
        s1 = controller(path, extra_group_multiplier=1)
        for counts in ((1, 3), (0, 0), (2, 0)):
            draw = observe(s1, s1.choose(), counts)
            if isinstance(draw, Draw):
                draw = observe(s1, draw, (0, 4) if counts == (0, 0) else (2,))
            row = s1.update(policy_steps=0 if draw.skipped else 2)
            if restart and row["skipped"]:
                state = json.loads(json.dumps(s1.state_dict()))
                with pytest.raises(ValueError, match="configuration"):
                    controller(path, resume=state)
                s1 = controller(path, extra_group_multiplier=1, resume=state)
        assert row["round"] == 3 and row["policy_step"] == 4 and row["budget_generated_tokens"] == 36
    assert (tmp_path / "True").read_bytes() == (tmp_path / "False").read_bytes()


def test_single_rank_uses_local_rollout_and_stops_before_drawing(tmp_path):
    s1 = controller(tmp_path / "ledger", world_size=1, limit=20)
    calls = []

    def sample(key, version):
        calls.append(key)
        return report(key, version, len(calls) - 1), key

    decision, local = select_round(s1, sample)
    assert len(calls) == 2 and local == calls[-1] and decision.accepted_ids == (local,)
    s1.update(policy_steps=2)
    assert select_round(s1, sample) is None and len(calls) == 2


def _worker(rank, uri, path):
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        s1 = controller(path, extra_group_multiplier=1) if rank == 0 else None
        for phase in ("filled", "skip", "error"):
            calls = []

            def sample(key, version):
                assert not torch.is_grad_enabled()
                calls.append((key, version))
                if phase == "error" and rank == 1:
                    raise ValueError("worker failure")
                k = 1 if rank == 0 or (phase == "filled" and len(calls) == 2) else 0
                return report(key, version, k), (key, torch.tensor(rank))

            if phase == "error":
                with pytest.raises(RuntimeError, match="worker failure"):
                    select_round(s1, sample)
                continue
            decision, local = select_round(s1, sample)
            assert len(calls) == (1 if rank == 0 else 2 if phase == "filled" else 3)
            assert {v for _, v in calls} == ({0} if phase == "filled" else {2})
            if phase == "filled":
                assert not decision.skipped and local[0] == decision.accepted_ids[rank] == calls[-1][0]
                assert local[1].item() == rank
            else:
                assert decision == Decision("retry_limit", ()) and local is None
            if rank == 0:
                s1.update(policy_steps=0 if decision.skipped else 2)
    finally:
        dist.destroy_process_group()


def test_gloo_two_ranks_keep_local_payload_skip_and_propagate_error(tmp_path):
    rendezvous = tmp_path / "rendezvous"
    uri = "file:///" + rendezvous.as_posix() if os.name == "nt" else rendezvous.as_uri()
    ledger = tmp_path / "ledger"
    mp.spawn(_worker, args=(uri, ledger), nprocs=2, join=True)
    records = [json.loads(line) for line in ledger.read_bytes().splitlines()]
    assert [r["skipped"] for r in records] == [False, True]
    assert records[-1]["budget_generated_tokens"] == 28 and records[-1]["train_tokens"] == 16
