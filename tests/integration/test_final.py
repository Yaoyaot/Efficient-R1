"""Synthetic only. Never load project data, model assets or held-out prompts."""

import hashlib
import json
import random

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from efficient_r1.evaluation import final
from efficient_r1.evaluation.training_stats import diagnostics


def test_resume_keeps_batches_and_streams(tmp_path, monkeypatch):
    rows = [dict(id=str(i), task="gsm8k", difficulty_bin="unrated") for i in range(89)]
    calls = []

    def batch(part, prompts, *args):
        calls.append(len(part))
        return [dict(row, draws=[random.random(), np.random.rand(), torch.rand(1).item()]) for row in part]

    monkeypatch.setattr(final, "evaluate_batch", batch)
    monkeypatch.setattr(final, "encode_prompts", lambda part, *_: [[0]] * len(part))
    cfg = dict(eval_seed=314159, eval_generation=dict(batch_size=2))

    def run(name, pause=False):
        return final._process(tmp_path / name, "job", rows, 0, torch.device("cpu"), cfg,
                              None, None, None, lambda: pause)

    assert run("full")
    calls.clear()
    assert not run("split", True)
    assert run("split")
    assert calls == [2] * 11 + [1]
    for path in (tmp_path / "full").rglob("*.chunk"):
        resume = tmp_path / "split" / path.relative_to(tmp_path / "full")
        assert resume.read_bytes() == path.read_bytes()
    resume.write_bytes(resume.read_bytes() + b"x")
    with pytest.raises(ValueError, match="Corrupt"):
        run("split")


def test_adapter_exact_installation(tmp_path, monkeypatch):
    actor = torch.nn.Linear(2, 3)
    names = list(dict(actor.named_parameters()))
    state = {k: torch.ones_like(p) for k, p in actor.named_parameters()}
    save_file(state, tmp_path / "adapter.safetensors")
    expected = hashlib.sha256(np.ones(9, dtype=np.float32).tobytes()).hexdigest()
    monkeypatch.setattr(final, "read_last", lambda _: (tmp_path, {"parameters": names}))
    final._install(actor, tmp_path, expected)
    assert not actor.training and actor(torch.ones(2)).tolist() == [3., 3., 3.]
    with pytest.raises(ValueError, match="differs"):
        final._install(actor, tmp_path, "wrong")


def test_training_diagnostics(tmp_path):
    def log(name, data):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(json.dumps(data).encode())
        return hashlib.sha256(path.read_bytes()).hexdigest()

    ledger = log("ledger.jsonl", dict(round=1, budget_generated_tokens=8, sampler_stats=dict(
        groups=dict(a=dict(p_hat=.5, correct=1, trials=4)))))
    samples = log("rank-0/samples.jsonl", dict(round=1, entropy=.8, reward_mean=.25,
                  completions=[dict(generated_tokens=2, finish_reason="eos")] * 4))
    steps = log("rank-0/steps.jsonl", dict(round=1, valid_tokens=8, kl_ref_k3=.01, kl_old_new=-.01, clip_fraction=.2))
    manifest = dict(cursor=dict(ledger_sha256=ledger), ranks=[dict(logs={"samples.jsonl": samples, "steps.jsonl": steps})])
    arm = dict(budget_generated_tokens=8, train_tokens=8, groups=1, steps=1, rounds=1,
               training_by_bin=dict(a=dict(groups=1, unique=1, tokens=8)), final_adapter_sha256="fixture",
               mixed_per_million=125000., zero_variance_rate=0., discarded_tokens=0, gpu_hours=0, subset_greedy_curve=[])
    result = diagnostics(tmp_path, manifest, arm, dict(a=2, b=2))
    assert result["bins"]["b"]["coverage"] == 0
    assert result["bins"]["a"]["exposure_ratio"] == 2
    assert result["calibration"] == [dict(decile=5, trials=4, predicted=.5, observed=.25)]
    assert result["curve"][0]["kl_old_new"] == -.01
    log("ledger.jsonl", {})
    with pytest.raises(ValueError, match="Frozen file"):
        diagnostics(tmp_path, manifest, arm, dict(a=2, b=2))


def test_aggregate_all_ranks_or_no_scores(tmp_path, monkeypatch):
    rows = [dict(id=str(i), task="countdown", difficulty_bin="n4-a") for i in range(81)]
    methods = {f"{m}-s{s}": {} for m in ("s0", "s3") for s in (123, 2026)}
    plans = {"countdown": (dict(manifest="fake", methods=["s0", "s3"], seeds=[123, 2026], eval_seed=314159),
                           dict(methods=methods))}
    monkeypatch.setattr(final, "PINS", dict(countdown=dict(splits=["test"])))
    monkeypatch.setattr(final, "read_split", lambda *args: rows)
    final._save(tmp_path / "identity", {})
    final._save(tmp_path / "training", {"countdown": {k: dict(bins={}) for k in methods}})
    with pytest.raises(ValueError, match="incomplete"):
        final.aggregate(tmp_path, plans)
    answer = dict(correctness=False, validity=False, reason="multiple_answers", finish_reason="eos",
                  token_ids=[1], generated_tokens=1, completion="secret")
    for key in methods:
        for rank in range(4):
            for path, label, part in final._chunks(tmp_path, f"countdown/{key}/test", rows, rank):
                final._save(path, dict(label=label, records=[dict(r, greedy=answer, samples=[answer]*4) for r in part]))
    final._save(tmp_path / "generated", {})
    report = final.aggregate(tmp_path, plans)
    assert report["question_runs"] == 324 and report["generated_tokens"] == 1620
    assert report["review_cases"] == 24 and "secret" not in (tmp_path / "summary.json").read_text()
    assert "secret" in (tmp_path / "review-local.json").read_text()
    assert report == final.aggregate(tmp_path, plans)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        final.aggregate(tmp_path, plans)
