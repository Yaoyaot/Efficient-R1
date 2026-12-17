"""Global generation accounting, using small exact examples and the real rollout API."""

import json
import random

import pytest
import torch

from efficient_r1.rollout.generate import generate
from efficient_r1.sampling.budget import GroupUsage, TokenBudget
from efficient_r1.sampling.uniform import UniformSampler
from test_rollout import OPTIONS, Scripted


SETTINGS = dict(limit=25, group_size=2, max_new_tokens=4, policy_epochs=2)
ROWS = [dict(id=str(i), task="countdown", split="train") for i in range(8)]


def usage(key, lengths, version=0):
    return GroupUsage(key, version, lengths, tuple("length" if n == 4 else "eos" for n in lengths))


def sampler(path, *, resume=None, rows=ROWS, seed=42, **settings):
    return UniformSampler(rows, path, seed=seed, world_size=2, resume=resume, **dict(SETTINGS, **settings))


def play(s0):
    ticket = s0.choose()
    a, b = ticket.prompt_ids
    assert a != b
    s0.charge(ticket, [usage(a, (2, 4), ticket.policy_version),
                       usage(b, (1, 3), ticket.policy_version)])
    return s0.update(policy_steps=2)


def test_global_reservation_release_and_stop_with_unused_tail(tmp_path):
    path = tmp_path / "ledger.jsonl"
    s0 = sampler(path)
    before = random.getstate()
    ticket = s0.choose()
    a, b = ticket.prompt_ids
    assert ticket.max_tokens == 16 and s0.budget.remaining == 9 and s0.budget.generated == 0
    with pytest.raises(RuntimeError, match="previous"):
        s0.choose()
    groups = [usage(a, (2, 4)), usage(b, (1, 3))]
    s0.charge(ticket, groups)
    assert s0.budget.generated == 10 and s0.budget.remaining == 15
    with pytest.raises(ValueError, match="charged"):
        s0.charge(ticket, groups)
    with pytest.raises(ValueError, match="epochs"):
        s0.update(policy_steps=0)
    row = s0.update(policy_steps=2)
    assert row["generated"] == row["accepted"] == 10 and row["discarded"] == 0
    assert row["train_tokens"] == 20 and row["policy_step"] == 2
    assert json.loads(path.read_bytes())["accepted_ids"] == [a, b]
    state = s0.state_dict()
    # 15 tokens could fit a single rank but cannot cover the next full global draw.
    assert s0.choose() is None and s0.state_dict() == state and random.getstate() == before
    with pytest.raises(RuntimeError, match="charged"):
        s0.update(policy_steps=2)


def test_eos_padding_truncation_and_exact_fit_with_real_generate(tmp_path):
    budget = TokenBudget(tmp_path / "ledger", **dict(SETTINGS, limit=12, max_new_tokens=3))
    ticket = budget.reserve(["a", "b"])
    counter = torch.zeros((), dtype=torch.long)
    batch = generate(Scripted().eval(), {"a": [3], "b": [4, 5]}, generated_counter=counter,
                     **dict(OPTIONS, policy_version=ticket.policy_version))
    groups = GroupUsage.from_samples(batch)
    assert groups[0].lengths == (1, 2) and groups[1].lengths == (3, 3)
    assert groups[1].finish_reasons == ("eos", "length")
    budget.charge(ticket, groups)
    row = budget.finish(accepted_ids=["a"], policy_steps=2)
    assert row["generated"] == int(counter) == 9 and row["remaining"] == 3
    assert row["accepted"] == 3 and row["discarded"] == 6 and row["train_tokens"] == 6
    batch.lengths[0] += 1
    with pytest.raises(ValueError, match="mask"):
        GroupUsage.from_samples(batch)


def test_rejected_draw_retry_and_reprobe_under_same_global_limit(tmp_path):
    budget = TokenBudget(tmp_path / "ledger", **dict(SETTINGS, limit=20))
    first = budget.reserve(["a"])
    budget.charge(first, [usage("a", (1, 2))])
    with pytest.raises(ValueError, match="distinct"):
        budget.reserve(["a"])
    retry = budget.reserve(["b"])
    assert retry.policy_version == first.policy_version == 0 and retry.attempt == 2
    with pytest.raises(ValueError, match="charged"):
        budget.charge(first, [usage("a", (1, 2))])
    budget.charge(retry, [usage("b", (4, 4))])
    with pytest.raises(ValueError, match="subset"):
        budget.finish(accepted_ids=["missing"], policy_steps=2)
    row = budget.finish(accepted_ids=[], policy_steps=0)
    assert row["skipped"] and row["discarded"] == 11 and row["policy_step"] == 0
    assert row["remaining"] == 9 and row["train_tokens"] == 0
    probe = budget.reserve(["a"])
    assert probe.round_id == 2 and probe.policy_version == 0
    budget.charge(probe, [usage("a", (2, 3))])
    row = budget.finish(policy_steps=2)
    assert row["budget_generated_tokens"] == 16 and row["accepted_tokens"] == 5
    assert row["train_tokens"] == 10 and row["remaining"] == 4
    with pytest.raises(ValueError, match="Insufficient"):
        budget.reserve(["c"])


@pytest.mark.parametrize("bad", [
    usage("z", (2, 3)), usage("a", (2, 3)), usage("b", (1,)), usage("b", (1, 3), 1),
    usage("b", (0, 2)), usage("b", (5, 2)), usage("b", (True, 1)), usage("b", (1.5, 2)),
    GroupUsage("b", 0, (1, 3), ("eos", "length")), GroupUsage("b", 0, (2, 2), ("eos", "pad")),
])
def test_bad_rank_report_never_partially_charges(tmp_path, bad):
    budget = TokenBudget(tmp_path / "ledger", **SETTINGS)
    ticket = budget.reserve(["a", "b"])
    with pytest.raises(ValueError):
        budget.charge(ticket, [usage("a", (1, 2)), bad])
    assert budget.generated == 0 and budget.remaining == 9
    with pytest.raises(RuntimeError, match="boundary"):
        budget.state_dict()
    budget.charge(ticket, [usage("a", (1, 2)), usage("b", (2, 3))])
    with pytest.raises(RuntimeError, match="boundary"):
        budget.state_dict()
    assert budget.finish(policy_steps=2)["generated"] == 8


def test_resume_replays_same_draws_without_rebilling_and_rejects_stale_state(tmp_path):
    path = tmp_path / "resumed"
    uninterrupted = sampler(tmp_path / "control", limit=46)
    expected = [play(uninterrupted) for _ in range(4)]
    partial = sampler(path, limit=46)
    assert play(partial) == expected[0]
    state = json.loads(json.dumps(partial.state_dict()))
    with pytest.raises(ValueError, match="counters"):
        sampler(path, limit=46, resume=dict(state, budget=dict(state["budget"], policy_step=0)))
    with pytest.raises(ValueError, match="settings"):
        sampler(path, limit=47, resume=state)
    for args in (dict(seed=43), dict(rows=ROWS[::-1])):
        with pytest.raises(ValueError, match="identity"):
            sampler(path, limit=46, resume=state, **args)
    restored = sampler(path, limit=46, resume=state)
    assert [play(restored) for _ in range(3)] == expected[1:]
    assert restored.choose() is None and restored.state_dict() == uninterrupted.state_dict()
    assert path.read_bytes() == (tmp_path / "control").read_bytes()
    with pytest.raises(ValueError, match="hash"):
        sampler(path, limit=46, resume=state)
    assert len(path.read_bytes().splitlines()) == 4
    with pytest.raises(FileExistsError):
        sampler(path)


def test_s0_uniform_draw_is_independent_of_data_labels_and_allows_cross_round_reuse(tmp_path):
    rows = [dict(row, task="gsm8k", answer="ignored") for row in ROWS[:2]]
    s0 = sampler(tmp_path / "ledger", rows=rows, limit=26)
    for step in (0, 2):
        row = play(s0)
        assert set(row["accepted_ids"]) == {"0", "1"} and row["rollout_version"] == step
    assert s0.choose() is None
    for invalid in (ROWS + ROWS[:1], ROWS + [dict(ROWS[0], id="extra", split="val")]):
        with pytest.raises(ValueError, match="training IDs"):
            sampler(tmp_path / "invalid", rows=invalid)


def test_interrupted_unsettled_round_blocks_stale_checkpoint(tmp_path):
    path = tmp_path / "ledger"
    s0 = sampler(path, limit=40)
    play(s0)
    state = s0.state_dict()
    ticket = s0.choose()
    with pytest.raises(ValueError, match="Unsettled"):
        sampler(path, limit=40, resume=state)
    s0.charge(ticket, [usage(key, (1, 2), 2) for key in ticket.prompt_ids])
    with pytest.raises(ValueError, match="Unsettled"):
        sampler(path, limit=40, resume=state)
    assert len(path.read_bytes().splitlines()) == 1
    s0.update(policy_steps=2)
    resumed = sampler(path, limit=40, resume=s0.state_dict())
    assert resumed.budget.generated == 16 and resumed.budget.policy_steps == 4
