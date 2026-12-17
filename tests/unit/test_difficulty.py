"""S2 hand calculations, deterministic draw quotas and boundary recovery."""

from collections import Counter
import json
from pathlib import Path
import random

import pytest

from efficient_r1.sampling.budget import GroupReport, GroupUsage
from efficient_r1.sampling.difficulty import DifficultySampler, History, mixed_probability
from efficient_r1.sampling.uniform import UniformSampler
from efficient_r1.utils.config import read_yaml_mapping


OPTIONS = read_yaml_mapping(Path("configs/difficulty.yaml"))
BASE = dict(seed=42, world_size=1, limit=10_000, group_size=4, max_new_tokens=4, policy_epochs=2)
ROWS = [dict(id=str(i), task="countdown", split="train", difficulty_bin=f"bin{i % 2}")
        for i in range(16)]


def sampler(path, rows=ROWS, **options):
    return DifficultySampler(rows, path, **{**BASE, **OPTIONS, **options})


def play(s2, counts=None, length=1):
    ticket = s2.choose()
    assert len(set(ticket.prompt_ids)) == s2.world_size
    if counts is None:
        counts = [int(key) % 5 for key in ticket.prompt_ids]
    reports = []
    for key, k in zip(ticket.prompt_ids, counts, strict=True):
        usage = GroupUsage(key, ticket.policy_version, (length,) * 4, ("eos",) * 4)
        reports.append(GroupReport(usage, tuple(i < k for i in range(4))))
    s2.charge(ticket, reports)
    return s2.update(policy_steps=2)


def test_cold_start_and_binary_outcomes():
    h = History()
    assert h.probability(50, .995) == .5
    assert mixed_probability(0, 4) == mixed_probability(1, 4) == 0
    for k, p, score in [(0, 1/6, 670/1296), (2, .5, .875), (4, 5/6, 670/1296)]:
        observed = h.observe(1, 0, k, 4, .995)
        assert observed.probability(1, .995) == pytest.approx(p)
        assert mixed_probability(p, 4) == pytest.approx(score)
    with pytest.raises(ValueError):
        mixed_probability(float("nan"), 4)


def test_lazy_decay_is_applied_once_and_prior_never_decays():
    h = History().observe(1, 0, 4, 4, .5)
    # Two intervening decay factors leave one success out of one effective trial.
    assert h.probability(3, .5) == pytest.approx(2/3)
    assert h.probability(3, .5) == pytest.approx(2/3)
    assert h.probability(10_000, .5) == .5
    updated = h.observe(3, 4, 0, 4, .5)
    assert updated == History(1., 5., 3, 4)
    assert updated.probability(3, .5) == pytest.approx(2/7)
    assert h.masses(3, .995) == pytest.approx((4 * .995**2, 4 * .995**2))
    for invalid in [(3, 4, 0), (4, 2, 3), (4, 6, 5)]:
        with pytest.raises(ValueError):
            updated.observe(*invalid, 4, .5)


def test_warmup_matches_s0_and_zero_variance_is_kept(tmp_path):
    s0 = UniformSampler(ROWS, tmp_path / "s0", **dict(BASE, world_size=2))
    s2 = sampler(tmp_path / "s2", world_size=2)
    first = s0.choose()
    row = play(s2, [0, 4])
    assert row["accepted_ids"] == first.prompt_ids
    assert row["generated"] == row["accepted"] == 8 and row["train_tokens"] == 16
    stats = row["sampler_stats"]
    assert stats["mixed"] == 0 and stats["rejected"] == 0
    for key, k in zip(first.prompt_ids, (0, 4)):
        obs = stats["groups"][key]
        assert obs["mode"] == "warmup" and obs["gap"] is None
        assert obs["p_hat"] == .5 and obs["score"] == .875
        assert s2.history(key) == History(k, 4., 1, 0)


def test_weighted_sampling_uses_pre_draw_history_and_ignores_cost(tmp_path, monkeypatch):
    s2 = sampler(tmp_path / "run", ROWS[:2], warmup_rounds=1, decay=.5)
    seen = play(s2, [4], length=4)["accepted_ids"][0]
    other = next(row["id"] for row in ROWS[:2] if row["id"] != seen)
    # At round two p for the seen ID is (2+1)/(2+2)=.75, and unseen p=.5.
    def check_weights(self, population, weights, k):
        assert k == 1
        assert dict(zip(population, weights)) == pytest.approx({seen: 174/256, other: .875})
        return [seen]

    monkeypatch.setattr(random.Random, "choices", check_weights)
    row = play(s2, [0], length=1)
    obs = row["sampler_stats"]["groups"][seen]
    assert obs["mode"] == "exploit" and obs["p_hat"] == .75 and obs["gap"] == 1
    assert obs["score"] == pytest.approx(174/256)
    assert s2.history(seen) == History(2., 6., 2, 2)


def test_oldest_in_pool_prefers_unseen_then_longest_gap(tmp_path):
    s2 = sampler(tmp_path / "run", ROWS[:3], warmup_rounds=0, exploit_percent=0,
                 explore_percent=0, reprobe_percent=100)
    rows = [play(s2, [0]) for _ in range(6)]
    keys = [row["accepted_ids"][0] for row in rows]
    assert len(set(keys[:3])) == 3 and keys[:3] == keys[3:]
    for row, key in zip(rows[3:], keys[3:]):
        obs = row["sampler_stats"]["groups"][key]
        assert obs["mode"] == "reprobe" and obs["gap"] == 3
        assert obs["p_hat"] == pytest.approx(1 / (4 * .995**3 + 2))


@pytest.mark.parametrize("world_size", [1, 4])
def test_quota_and_resume_keep_identical_draws_and_ledgers(tmp_path, world_size):
    options = dict(world_size=world_size, candidate_pool_size=8)
    before = random.getstate()
    for restart in (False, True):
        path = tmp_path / str(restart)
        s2 = sampler(path, **options)
        modes = Counter()
        for i in range(40):
            row = play(s2)
            assert row["rollout_version"] == i * 2
            modes.update(group["mode"] for group in row["sampler_stats"]["groups"].values())
            if restart and i == 26:
                checkpoint = json.loads(json.dumps(s2.state_dict()))
                s2 = sampler(path, resume=checkpoint, **options)
        assert modes == dict(warmup=20 * world_size, exploit=15 * world_size,
                             explore=3 * world_size, reprobe=2 * world_size)
    assert random.getstate() == before
    assert (tmp_path / "True").read_bytes() == (tmp_path / "False").read_bytes()


def test_no_history_mutation_on_bad_reports_or_insufficient_budget(tmp_path):
    s2 = sampler(tmp_path / "run", world_size=2, limit=32)
    ticket = s2.choose()
    a, b = ticket.prompt_ids
    group = lambda key, version: GroupUsage(key, version, (1,) * 4, ("eos",) * 4)
    good = GroupReport(group(a, 0), (True,) * 4)
    for bad in (GroupReport(group("test", 0), (True,) * 4),
                GroupReport(group(b, 0), (.5,) * 4), GroupReport(group(b, 1), (False,) * 4)):
        with pytest.raises(ValueError):
            s2.charge(ticket, [good, bad])
        assert s2.budget.generated == 0 and s2.history(a) == History()
    s2.charge(ticket, [good, GroupReport(group(b, 0), (False,) * 4)])
    with pytest.raises(RuntimeError, match="boundary"):
        s2.state_dict()
    s2.update(policy_steps=2)
    state = s2.state_dict()
    assert s2.choose() is None and s2.state_dict() == state
    with pytest.raises(ValueError, match="training ID"):
        s2.history("test")


def test_resume_rejects_modified_history_or_settings(tmp_path):
    path = tmp_path / "run"
    s2 = sampler(path)
    key = play(s2, [1])["accepted_ids"][0]
    snapshot = s2.state_dict()
    with pytest.raises(ValueError, match="settings"):
        sampler(path, resume=snapshot, decay=.9)
    with pytest.raises(ValueError, match="settings"):
        sampler(path, [dict(row, difficulty_bin="changed") for row in ROWS], resume=snapshot)
    snapshot["history"][key]["trial_mass"] = 8.
    with pytest.raises(ValueError, match="mismatch"):
        sampler(path, resume=snapshot)
    assert s2.history(key).trial_mass == 4.


@pytest.mark.parametrize("options", [dict(decay=0), dict(reprobe_percent=11),
                                     dict(world_size=4, candidate_pool_size=3), dict(warmup_rounds=-1)])
def test_invalid_settings_fail_before_creating_a_ledger(tmp_path, options):
    with pytest.raises(ValueError):
        sampler(tmp_path / "bad", **options)
    assert not (tmp_path / "bad").exists()


def test_train_only(tmp_path):
    with pytest.raises(ValueError, match="training IDs"):
        sampler(tmp_path / "bad", [dict(ROWS[0], split="val")])
