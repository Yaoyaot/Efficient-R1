"""Offline synthetic Qwen2 checks. The tiny vocabulary is not a quality benchmark."""

import copy
import json
from pathlib import Path

import pytest
import torch

from efficient_r1.algorithms.grpo import grpo_loss
from efficient_r1.models.lora import attach_lora
from efficient_r1.rollout.buffer import collect
from efficient_r1.trainers.grpo import update
from efficient_r1.trainers.online_loop import resolve, run_rounds, training_rows
from efficient_r1.utils.config import load_config
from efficient_r1.utils.logging import create_run, open_run


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield
    torch.set_num_threads(previous)


class TinyTokenizer:
    eos_token_id = pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        assert messages[-1] == {"role": "user", "content": "Make 14"}
        return "Make 14"

    def __call__(self, text, **kwargs):
        return {"input_ids": [1, 2]}

    def decode(self, ids, **kwargs):
        return "Answer: 2*(3+4)" if ids and ids[0] % 2 else "Answer: 2+3+4"


def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = resolve(load_config(Path("configs/grpo_smoke.yaml")))
    config["generation"]["max_new_tokens"] = 4
    base = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=0,
        bos_token_id=1, attention_dropout=0.))
    policy = attach_lora(base, config["start"]["lora"]).eval()
    reference = copy.deepcopy(policy).requires_grad_(False).eval()
    rows = [dict(id=str(i), task="countdown", split="train", prompt="Make 14", answer="14",
                 target=14, numbers=[2, 3, 4], source_revision="tiny", metadata={},
                 difficulty_bin="tiny") for i in range(config["train"]["rounds"])]
    return policy, reference, rows, config


def test_online_two_epochs_fresh_policy_frozen_ref_and_accounting(tmp_path):
    policy, reference, rows, config = tiny()
    original = copy.deepcopy(reference.state_dict())
    counter = torch.zeros((), dtype=torch.long)
    result = run_rounds(policy, reference, TinyTokenizer(), rows, config, directory=tmp_path,
                        metadata={}, state={}, counter=counter)
    assert result["steps"] == 20 and result["signal"] == "UPDATED"
    assert result["first_ratio_max_deviation"] == 0
    assert result["second_ratio_max_deviation"] > 0
    assert result["changed_steps"] >= result["mixed_groups"] > 0
    assert all(torch.equal(p, original[k]) for k, p in reference.state_dict().items())
    logs = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    groups = [json.loads(line) for line in (tmp_path / "samples.jsonl").read_text().splitlines()]
    assert len(groups) == 10 and len(logs) == 20
    assert [s["rollout_version"] for s in logs] == [i // 2 * 2 for i in range(20)]
    assert [s["policy_version"] for s in logs] == list(range(20))
    assert all(0 < s["entropy"] <= 2.08 and s["denominator"] == 4 for s in logs)
    total = sum(len(c["token_ids"]) for g in groups for c in g["completions"])
    assert total == int(counter) == result["budget_generated_tokens"] == result["train_tokens"] // 2
    assert result["train_tokens"] == sum(s["valid_tokens"] for s in logs)


def test_no_signal_is_not_a_parameter_update(tmp_path):
    policy, reference, rows, config = tiny()
    config["train"]["rounds"] = 1
    tokenizer = TinyTokenizer()
    tokenizer.decode = lambda *args, **kwargs: ""
    result = run_rounds(policy, reference, tokenizer, rows[:1], config, directory=tmp_path,
                        metadata={}, state={}, counter=torch.zeros((), dtype=torch.long))
    assert result["signal"] == "NO_SIGNAL" and result["steps"] == 2
    assert result["changed_steps"] == result["nonzero_grad_steps"] == result["mixed_groups"] == 0


@pytest.mark.parametrize("reduction", ["sequence", "token"])
def test_microbatch_matches_full_gradient(reduction):
    policy, ref, _, config = tiny()
    full = copy.deepcopy(policy)
    batch = collect(policy, ref, {"p": [1, 2]}, score_batch_size=1, policy_version=0,
                    pad_id=0, eos_ids={0}, **config["generation"])
    advantages = torch.tensor([1., -1., -1., 1.])
    settings = dict(config["loss"], reduction=reduction)
    result = update(policy, torch.optim.SGD(policy.parameters(), lr=.01), batch, advantages,
                    rollout_version=0, train=config["train"], loss=settings)
    new = batch.score_new(full, rollout_version=0)
    target = grpo_loss(new, batch.old_logp, batch.ref_logp, advantages, batch.batch.action_mask,
                       **settings)
    target.mean().backward()
    torch.nn.utils.clip_grad_norm_(full.parameters(), config["train"]["max_grad_norm"])
    assert result["denominator"] == target.denominator and result["grad_norm"] > 0
    for p, q in zip(policy.parameters(), full.parameters()):
        if p.requires_grad:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)


def test_unpinned_split_rejected_before_sampling(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"task": "countdown", "splits": {"train": {"sha256": "other"}}}))
    with pytest.raises(ValueError, match="pinned"):
        training_rows(dict(manifest=str(path), train_sha256="pinned"))


def test_resolved_offline_run_roundtrip(tmp_path):
    config = resolve(load_config(Path("configs/grpo_smoke.yaml")))
    directory = create_run(tmp_path, config)
    assert open_run(tmp_path, directory.name) == config
    small, main = config["models"]
    assert small["label"] == "0.5B" and main["label"] == "1.5B"
    assert dict(main["files"])["model.safetensors"] == config["start"]["base_sha256"]


def test_failed_rescore_preserves_generated_cost(monkeypatch):
    policy, reference, _, config = tiny()
    counter = torch.zeros((), dtype=torch.long)

    def fail(*args, **kwargs):
        raise FloatingPointError("bad reference scores")

    monkeypatch.setattr(reference, "forward", fail)
    with pytest.raises(FloatingPointError, match="bad reference"):
        collect(policy, reference, {"p": [1, 2]}, score_batch_size=1, policy_version=0,
                pad_id=0, eos_ids={0}, generated_counter=counter, **config["generation"])
    assert 4 <= counter.item() <= 16
