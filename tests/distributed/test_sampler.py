"""A rank-zero S3 ledger must match the same uninterrupted draw on one CPU."""

from collections import Counter
from datetime import timedelta
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from efficient_r1.distributed.sampler import commit_round, select_round
from efficient_r1.sampling.bds import BDSSampler
from efficient_r1.sampling.budget import GroupReport, GroupUsage
from efficient_r1.sampling.difficulty import DifficultySampler
from efficient_r1.sampling.uniform import UniformSampler
from efficient_r1.utils.config import read_yaml_mapping


ROWS = [dict(id=str(i), split="train", task="countdown", difficulty_bin=f"bin{i%3}") for i in range(20)]
BASE = dict(seed=42, limit=1536, group_size=4, max_new_tokens=32, policy_epochs=2)
DIFFICULTY = dict(read_yaml_mapping(Path("configs/difficulty.yaml")), warmup_rounds=1)
COST = read_yaml_mapping(Path("configs/bds.yaml"))


def _sampler(path, resume=None):
    return BDSSampler(ROWS, path, world_size=2, resume=resume, **BASE, **DIFFICULTY, **COST)


def _report(rank, key, version):
    usage = GroupUsage(key, version, (1 + 30 * rank,) * 4, ("eos",) * 4)
    return GroupReport(usage, tuple(i < int(key) % 5 for i in range(4)))


def _worker(rank, uri, path):
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        sampler = _sampler(path) if rank == 0 else None
        calls = []

        def sample(key, version):
            assert not torch.is_grad_enabled()
            calls.append((key, version))
            return _report(rank, key, version), (key, torch.tensor(rank))

        for i in range(11):
            decision, payload = select_round(sampler, sample)
            assert not decision.skipped and len(set(decision.accepted_ids)) == 2
            assert calls[-1] == (decision.accepted_ids[rank], i * 2)
            assert payload[0] == calls[-1][0] and payload[1].item() == rank
            if i == 0:
                with pytest.raises(ValueError, match="disagree"):
                    commit_round(sampler, policy_steps=rank * 2)
                assert path.stat().st_size == 0
            row = commit_round(sampler, policy_steps=2)
            if rank == 0:
                assert row["budget_generated_tokens"] == 128 * (i + 1)
                assert row["accepted_ids"] == decision.accepted_ids
                if i == 4:
                    state = json.loads(json.dumps(sampler.state_dict()))
                    sampler = _sampler(path, state)
            else:
                assert row is None
        assert select_round(sampler, sample) is None and len(calls) == 11
    finally:
        dist.destroy_process_group()


def test_gloo_global_draw_restarts_and_stops_together(tmp_path):
    rendezvous = tmp_path / "rendezvous"
    uri = "file:///" + rendezvous.as_posix() if os.name == "nt" else rendezvous.as_uri()
    ledger = tmp_path / "distributed"
    mp.spawn(_worker, args=(uri, ledger), nprocs=2, join=True)
    control = _sampler(tmp_path / "central")
    modes = Counter()
    denominators = set()
    for _ in range(11):
        draw = control.choose()
        control.charge(draw, [_report(rank, key, draw.policy_version)
                              for rank, key in enumerate(draw.prompt_ids)])
        row = control.update(policy_steps=2)
        for obs in row["sampler_stats"]["groups"].values():
            modes[obs["mode"]] += 1
            if obs["mode"] == "exploit":
                denom = max(4 * obs["estimated_cost"], COST["cost_floor"])
                denominators.add(denom)
                assert obs["score"] == pytest.approx(obs["mixed_probability"] / denom)
    assert modes == dict(warmup=2, exploit=15, explore=3, reprobe=2)
    assert min(denominators) == 64 < max(denominators)
    assert row["remaining"] == 128 and row["train_tokens"] == 2816
    assert control.choose() is None
    assert ledger.read_bytes() == (tmp_path / "central").read_bytes()


@pytest.mark.parametrize("sampler_cls,settings", [(UniformSampler, {}), (DifficultySampler, DIFFICULTY)])
def test_unfiltered_baselines_share_selection_and_commit(tmp_path, sampler_cls, settings):
    sampler = sampler_cls(ROWS, tmp_path / "ledger", world_size=1, **BASE, **settings)
    decision, payload = select_round(sampler, lambda key, v: (_report(0, key, v), key))
    assert decision.accepted_ids == (payload,)
    assert commit_round(sampler, policy_steps=2)["budget_generated_tokens"] == 4
