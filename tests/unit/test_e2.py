"""Offline E2 with a tiny random Qwen2. No downloaded weights or quality claims."""

import copy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from efficient_r1.algorithms.ppo import ppo_loss
from efficient_r1.models.value_head import ActorCritic
from efficient_r1.trainers import e2
from efficient_r1.trainers.ppo import build_targets, collect_ppo, explained_variance, update_ppo
from efficient_r1.utils.checkpoint import read_last
from efficient_r1.utils.config import load_config
from efficient_r1.utils.logging import create_run
from test_grpo_smoke import TinyTokenizer, tiny


@pytest.fixture
def cfg(monkeypatch):
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            config = e2.resolve_e2(load_config(Path("configs/ppo_smoke.yaml")))
            config["generation"]["max_new_tokens"] = 4
            rows = tiny()[2]

            def load(*args):
                policy, ref, _, _ = tiny()
                return policy, ref, TinyTokenizer()

            monkeypatch.setattr(e2, "_load", load)
            monkeypatch.setattr(e2, "training_rows", lambda _: rows)
            yield config
    finally:
        torch.set_num_threads(prev)


def test_kl_has_gradient_only_on_current_policy_and_ev_handles_constants():
    new = torch.tensor([[0., float("nan")]], requires_grad=True)
    ref = torch.tensor([[.5, float("nan")]], requires_grad=True)
    z = torch.zeros_like(new)
    out = ppo_loss(new, z, z, z, z, torch.tensor([[True, False]]), ref_logp=ref)
    out.ref_kl_sum.backward()
    assert new.grad[0, 0].item() == pytest.approx(1 - torch.exp(torch.tensor(.5)).item())
    assert new.grad[0, 1] == 0 and ref.grad is None
    x = torch.tensor([1., 2., 3.])
    assert explained_variance(x, x) == 1
    assert explained_variance(x, torch.ones_like(x)) is None
    assert explained_variance(-x, x) == -3


def test_ppo_accumulation_matches_full_batch_and_kl(cfg):
    policy, ref, _, _ = tiny()
    model = ActorCritic(policy).eval()
    full = copy.deepcopy(model)
    rollout = collect_ppo(model, ref, {"q": [1, 2]}, score_batch_size=1, policy_version=0,
                          pad_id=0, eos_ids={0}, **cfg["generation"])
    mask = rollout.batch.action_mask
    # Move the fixed reference away from the actor to exercise a nonzero penalty.
    rollout.ref_logp[mask] -= .25
    targets = build_targets(torch.tensor([1., 0., 1., 0.]), rollout.old_values, mask, **cfg["gae"])
    results = []
    for size, net in [(1, model), (4, full)]:
        optimizer = torch.optim.SGD(net.parameters(), lr=.01)
        result = update_ppo(net, optimizer, rollout, targets, rollout_version=0,
                            train=dict(cfg["train"], microbatch_size=size),
                            loss=cfg["ppo_loss"], probe_policy=True)
        assert result["denominator"] == int(mask.sum())
        assert result["kl_ref_k3"] > 0 and result["policy_only_grad_norm"] > 0
        assert result["loss"] == pytest.approx(result["policy_loss"] + .5 * result["value_loss"]
                                               + .01 * result["kl_ref_k3"], abs=1e-6)
        results.append(result)
    for metric in ("loss", "explained_variance", "grad_norm", "policy_only_grad_norm"):
        assert results[0][metric] == pytest.approx(results[1][metric], abs=1e-5)
    for a, b in zip(model.parameters(), full.parameters(), strict=True):
        if a.requires_grad:
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)


def test_paired_run_reloads_critic_optimizer_rng_and_matches_continuous(cfg, tmp_path):
    device = torch.device("cpu")
    summary = e2._experiment(cfg, tmp_path, device)
    root = tmp_path / summary["run_id"]
    assert summary["status"] == "PASS" and summary["first_sample_equal"]
    assert summary["ppo"]["restored_round"] == 5 and summary["ppo"]["critic_changed_steps"] == 20
    assert summary["ppo"]["ev_defined_steps"] > 0 and summary["ppo"]["policy_only_grad_norm_first"] > 0
    assert summary["ppo"]["steps"] == summary["grpo"]["steps"] == 20
    assert summary["ppo_minus_grpo"]["budget_generated_tokens"] == (
        summary["ppo"]["budget_generated_tokens"] - summary["grpo"]["budget_generated_tokens"])
    with pytest.raises(ValueError, match="already completed"):
        e2._experiment(cfg, tmp_path, device, resume=root.name)
    control = create_run(tmp_path, cfg)
    e2._segment(control, cfg, e2.training_rows(cfg), device, "ppo", {}, torch.zeros((), dtype=torch.long))
    left, right = [read_last(d)[0] for d in (root, control)]
    weights = [load_file(d / "adapter.safetensors") for d in (left, right)]
    torch.testing.assert_close(*weights, atol=0, rtol=0)
    saved = [torch.load(d / "training.pt", weights_only=True, map_location="cpu") for d in (left, right)]
    # The host RNG includes a string identifying the NumPy generator.
    rng_a, rng_b = [s.pop("rng")[0] for s in saved]
    assert torch.equal(rng_a.pop("cpu"), rng_b.pop("cpu"))
    assert rng_a == rng_b
    torch.testing.assert_close(*saved, atol=0, rtol=0)
    a, b = [e2._records(d / "ppo" / "samples.jsonl") for d in (root, control)]
    for group, original in zip(a, b, strict=True):
        for key in ("completions", "advantages", "old_values", "returns", "ref_logp"):
            assert group[key] == original[key]
        for i, completion in enumerate(group["completions"]):
            rewards = group["rewards"][i]
            assert len(rewards) == completion["generated_tokens"] and not any(rewards[:-1])
            assert group["returns"][i][-1] == pytest.approx(completion["reward"], abs=1e-6)


def test_manual_pause_rejects_modified_log_before_any_more_sampling(cfg, tmp_path):
    device = torch.device("cpu")
    e2._experiment(cfg, tmp_path, device, stop_after=5)
    (root,) = tmp_path.iterdir()
    assert not (root / "summary.json").exists()
    assert json.loads((root / "ppo" / "midpoint.json").read_bytes())["steps"] == 10
    log = root / "ppo" / "steps.jsonl"
    with log.open("ab") as f:
        f.write(b"uncommitted")
    with pytest.raises(ValueError, match="Log prefix"):
        e2._experiment(cfg, tmp_path, device, resume=root.name)
    assert log.read_bytes().endswith(b"uncommitted")
