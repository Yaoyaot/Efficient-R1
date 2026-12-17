"""CPU contracts for action alignment, padding, E1 references and policy lifetime."""

import copy
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from efficient_r1.models.lora import attach_lora
from efficient_r1.models.reference import load_m1_pair
from efficient_r1.rollout.buffer import collect
from efficient_r1.rollout.generate import generate
from efficient_r1.rollout.logprobs import action_log_probs, score_actions
from efficient_r1.utils.config import read_yaml_mapping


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


def test_shift_temperature_and_exact_gradient_mask():
    ids = torch.tensor([[1, 0, 1, 0, 0]])
    mask = torch.tensor([[False, True, True, False]])
    logits = torch.zeros(1, 5, 2)
    logits[0, 1, 0] = 0.5 * math.log(3)
    logits.requires_grad_()
    out = action_log_probs(logits, ids, mask, 0.5)
    torch.testing.assert_close(out, torch.tensor([[0., math.log(0.25), math.log(0.5), 0.]]))
    out.sum().backward()
    torch.testing.assert_close(logits.grad, torch.tensor(
        [[[0., 0.], [-1.5, 1.5], [1., -1.], [0., 0.], [0., 0.]]]))
    assert action_log_probs(logits.bfloat16(), ids, mask, 1.).dtype == torch.float32


@pytest.mark.parametrize("temp", [0, -1, float("nan"), float("inf")])
def test_invalid_temperature(temp):
    with pytest.raises(ValueError, match="Temperature"):
        action_log_probs(torch.zeros(1, 2, 2), torch.tensor([[0, 1]]), torch.tensor([[True]]), temp)


def test_bad_logits_and_empty_actions():
    logits = torch.tensor([[[float("nan"), 0.], [0., 0.]]])
    ids = torch.tensor([[0, 1]])
    with pytest.raises(FloatingPointError):
        action_log_probs(logits, ids, torch.tensor([[True]]), 1.)
    with pytest.raises(ValueError):
        action_log_probs(logits, ids, torch.tensor([[False]]), 1.)


class Scripted(torch.nn.Module):
    config = SimpleNamespace(max_position_embeddings=12, vocab_size=8)

    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, **kwargs):
        step = past_key_values or 0
        if step == 0:
            assert input_ids.tolist() == [[0, 3], [0, 3], [4, 5], [4, 5]]
            assert position_ids.tolist() == [[0, 0], [0, 0], [0, 1], [0, 1]]
        else:
            assert input_ids.shape == (4, 1)
        forced = [[0, 2, 3, 4], [7, 1, 2, 3], [6, 5, 0, 4]][step]
        logits = torch.full((4, 1, 8), -1000.)
        logits[range(4), 0, forced] = 0.
        return SimpleNamespace(logits=logits, past_key_values=step + 1)


OPTIONS = dict(group_size=2, policy_version=3, temperature=0.8, max_prompt_tokens=5,
               max_new_tokens=3, pad_id=0, eos_ids={0, 1})


def test_real_eos_pad_same_id_multiple_stops_and_truncation():
    out = generate(Scripted().eval(), {"a": [3], "b": [4, 5]}, **OPTIONS)
    assert out.prompt_ids == ("a", "b") and out.group_size == 2
    assert out.completion_ids() == [[0], [2, 1], [3, 2, 0], [4, 3, 4]]
    assert out.finish_reasons == ("eos", "eos", "eos", "length")
    assert out.lengths.tolist() == [1, 2, 3, 3]
    assert out.action_mask.tolist() == [[0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 1], [0, 1, 1, 1]]
    assert out.attention_mask[0].tolist() == [0, 1, 1, 0, 0]
    assert not out.sampling_logp.requires_grad


def test_reject_invalid_generation_and_padding():
    model = Scripted()
    with pytest.raises(ValueError, match="eval"):
        generate(model, {"a": [1]}, **OPTIONS)
    with pytest.raises(ValueError, match="truncation"):
        generate(model.eval(), {"a": [3] * 6}, **OPTIONS)
    with pytest.raises(ValueError, match="visible"):
        score_actions(model, torch.tensor([[0, 3]]), torch.tensor([[False, True]]),
                      torch.tensor([[True]]), 1.)


def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
        eos_token_id=1, pad_token_id=0, use_cache=False,
    )).eval()


def test_padding_invariance():
    model = tiny()
    ids = torch.tensor([[0, 0, 4, 5, 6, 1], [4, 5, 6, 1, 0, 0]])
    mask = torch.tensor([[0, 0, 0, 1, 1], [0, 1, 1, 0, 0]], dtype=torch.bool)
    scores = score_actions(model, ids, ids != 0, mask, 0.8)
    torch.testing.assert_close(scores[0, 3:], scores[1, 1:3], atol=1e-6, rtol=1e-5)


def test_nonzero_m1_adapter_and_two_rollout_versions(tmp_path):
    from safetensors.torch import save_file
    from peft import get_peft_model_state_dict

    start = read_yaml_mapping(Path(__file__).resolve().parents[2] / "configs/rl_start.yaml")
    base = tiny()
    initial = attach_lora(copy.deepcopy(base), start["lora"]).eval()
    with torch.no_grad():
        for name, param in initial.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)
    spec = start["tasks"]["countdown"]
    file = tmp_path / start["run_id"] / spec["checkpoint"] / "adapter_model.safetensors"
    file.parent.mkdir(parents=True)
    save_file(get_peft_model_state_dict(initial, save_embedding_layers=False), file)
    args = dict(start=start, task="countdown", runs_dir=tmp_path, verified_base_sha256=start["base_sha256"])
    with pytest.raises(ValueError, match="SHA256"):
        load_m1_pair(base, **args)
    spec["adapter_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    probe = torch.tensor([[3, 4]])
    before = base(probe).logits.detach()
    policy, ref = load_m1_pair(base, **args)
    assert not torch.equal(before, ref(probe).logits)
    torch.testing.assert_close(initial(probe).logits, ref(probe).logits, rtol=0, atol=0)
    prompts = {"a": [3], "b": [3, 4]}
    first = collect(policy, ref, prompts, score_batch_size=2, **OPTIONS)
    old, fixed = first.old_logp.clone(), first.ref_logp.clone()
    assert not old.requires_grad and not fixed.requires_grad
    torch.testing.assert_close(first.batch.sampling_logp, old, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(old, fixed)
    new = first.score_new(policy, rollout_version=3)
    torch.testing.assert_close(new, old)
    assert new.requires_grad
    (-new.sum()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())
    assert all(p.grad is None and not p.requires_grad for p in ref.parameters())
    torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=0.01).step()
    assert torch.equal(old, first.old_logp) and torch.equal(fixed, first.ref_logp)
    assert not torch.allclose(first.score_new(policy, rollout_version=3), old)
    torch.testing.assert_close(initial(probe).logits, ref(probe).logits, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Stale"):
        first.score_new(policy, rollout_version=4)
    second = collect(policy, ref, prompts, score_batch_size=2, **dict(OPTIONS, policy_version=4))
    torch.testing.assert_close(second.old_logp, second.score_new(policy, rollout_version=4))
    assert not torch.allclose(second.old_logp, second.ref_logp)
