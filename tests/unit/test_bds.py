"""Hand-check S3 against cost, history, budget and restart invariants."""

from collections import Counter
import json
from pathlib import Path
import random

import pytest

from efficient_r1.sampling.bds import BDSSampler, bds_score
from efficient_r1.sampling.budget import GroupReport, GroupUsage
from efficient_r1.utils.config import read_yaml_mapping


SETTINGS = {**read_yaml_mapping(Path("configs/difficulty.yaml")),
            **read_yaml_mapping(Path("configs/bds.yaml"))}
ROWS = [dict(id=str(i), task="countdown", split="train", difficulty_bin=f"bin{i % 2}")
        for i in range(12)]


def make(path, rows=ROWS, **overrides):
    options = dict(seed=42, world_size=1, limit=100_000, group_size=4, max_new_tokens=100,
                   policy_epochs=2, **SETTINGS)
    return BDSSampler(rows, path, **{**options, **overrides})


def report(key, version, lengths, k):
    reasons = tuple("length" if n == 100 else "eos" for n in lengths)
    return GroupReport(GroupUsage(key, version, lengths, reasons), tuple(i < k for i in range(4)))


def play(sampler, lengths=(20, 20, 20, 20), k=2):
    ticket = sampler.choose()
    sampler.charge(ticket, [report(key, ticket.policy_version, lengths, k) for key in ticket.prompt_ids])
    return sampler.update(policy_steps=2)


def test_score_uses_group_cost_and_floor():
    assert bds_score(.5, 4, 20, 64) == pytest.approx(.875 / 80)
    assert bds_score(.5, 4, 80, 64) == pytest.approx(.875 / 320)
    assert bds_score(.5, 4, 1, 64) == bds_score(.5, 4, 16, 64) == .875 / 64
    assert bds_score(0, 4, 1, 64) == bds_score(1, 4, 1, 64) == 0
    for value in (0, -1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            bds_score(.5, 4, value, 64)


def test_ema_uses_pre_draw_cost_and_all_outcomes_including_length_limit(tmp_path):
    s3 = make(tmp_path / "ledger", ROWS[:1])
    first = play(s3, (10, 30, 60, 100), k=0)
    obs = first["sampler_stats"]["groups"]["0"]
    assert obs["estimated_cost"] == 100 and obs["observed_cost"] == 50
    assert obs["score"] == .875 / 400 and obs["ema_cost"] == 90
    assert first["generated"] == first["accepted"] == 200
    second = play(s3, (10,) * 4, k=4)
    obs = second["sampler_stats"]["groups"]["0"]
    assert obs["estimated_cost"] == 90 and obs["ema_cost"] == 74
    assert obs["score"] == pytest.approx(obs["mixed_probability"] / 360)
    assert second["budget_generated_tokens"] == 240 and second["train_tokens"] == 480
    assert s3.history("0").trial_mass == pytest.approx(4 * .995 + 4)


def test_cold_median_uses_completed_rounds_and_includes_every_rank(tmp_path):
    s3 = make(tmp_path / "ledger", world_size=2)
    draw = s3.choose()
    a, b = draw.prompt_ids
    s3.charge(draw, [report(a, 0, (1, 1, 2, 2), 0), report(b, 0, (9, 9, 50, 80), 3)])
    row = s3.update(policy_steps=2)
    assert all(g["estimated_cost"] == 100 for g in row["sampler_stats"]["groups"].values())
    unseen = next(key for key in s3.ids if key not in (a, b))
    assert s3.estimated_cost(unseen) == 5.5
    assert s3.estimated_cost(a) == pytest.approx(80.3)
    assert s3.estimated_cost(b) == pytest.approx(87.4)
    assert sum(x["seen"] for x in s3.coverage().values()) == 2
    with pytest.raises(ValueError, match="training ID"):
        s3.estimated_cost("unknown")


def test_exploitation_weights_reach_random_draw_without_cost_leakage(tmp_path, monkeypatch):
    s3 = make(tmp_path / "ledger", ROWS[:2], warmup_rounds=1, ema_alpha=1.)
    key = play(s3, (1, 1, 1, 77))["accepted_ids"][0]
    other = "1" if key == "0" else "0"
    # Both probabilities are 0.5. Seen cost is the mean 20, unseen median 1 hits the floor.
    def check_weights(self, population, weights, k):
        assert dict(zip(population, weights)) == pytest.approx({key: .875 / 80, other: .875 / 64})
        return [other]

    monkeypatch.setattr(random.Random, "choices", check_weights)
    row = play(s3, (100,) * 4)
    assert row["sampler_stats"]["groups"][other]["mode"] == "exploit"
    assert row["sampler_stats"]["groups"][other]["estimated_cost"] == 1
    assert row["generated"] == 400


def test_quota_resume_reproduces_weights_and_selection_on_small_batches(tmp_path):
    for restart in (False, True):
        path = tmp_path / str(restart)
        s3 = make(path)
        modes = Counter()
        for i in range(40):
            row = play(s3, (1 + i,) * 4, k=i % 5)
            modes.update(g["mode"] for g in row["sampler_stats"]["groups"].values())
            if restart and i == 26:
                state = json.loads(json.dumps(s3.state_dict()))
                s3 = make(path, resume=state)
        assert modes == dict(warmup=20, exploit=15, explore=3, reprobe=2)
    assert (tmp_path / "True").read_bytes() == (tmp_path / "False").read_bytes()


def test_reject_changed_config_corrupt_histogram_and_stale_report(tmp_path):
    path = tmp_path / "ledger"
    s3 = make(path)
    ticket = s3.choose()
    key = ticket.prompt_ids[0]
    with pytest.raises(ValueError, match="policy"):
        s3.charge(ticket, [report(key, 1, (20,) * 4, 2)])
    assert s3.estimated_cost(key) == 100 and s3.budget.generated == 0
    s3.charge(ticket, [report(key, 0, (20,) * 4, 2)])
    s3.update(policy_steps=2)
    snapshot = s3.state_dict()
    for change in (dict(ema_alpha=.3), dict(cost_floor=32)):
        with pytest.raises(ValueError, match="cost settings"):
            make(path, resume=snapshot, **change)
    snapshot["cost"]["histogram"][20] += 1
    with pytest.raises(ValueError, match="checkpoint"):
        make(path, resume=snapshot)
    assert s3.state_dict()["cost"]["histogram"][20] == 4


def test_low_estimates_never_relax_hard_reservation(tmp_path):
    s3 = make(tmp_path / "ledger", limit=403, ema_alpha=1.)
    play(s3, (1,) * 4)
    assert s3.budget.remaining == 399 and s3.choose() is None


@pytest.mark.parametrize("setting", [dict(ema_alpha=0), dict(ema_alpha=1.1),
                                    dict(ema_alpha=float("nan")), dict(cost_floor=0)])
def test_bad_cost_parameters(tmp_path, setting):
    with pytest.raises(ValueError):
        make(tmp_path / "ledger", **setting)
