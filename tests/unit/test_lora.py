"""CPU-only LoRA checks on a tiny randomly initialized Qwen2, without downloads."""

import pytest
import torch

from efficient_r1.models.lora import attach_lora, projection_shapes
from efficient_r1.trainers.sft import sft_loss
from scripts.check_lora import check_checkpoint


SETTINGS = {"rank": 2, "alpha": 4, "dropout": 0.0,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        yield Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=1, tie_word_embeddings=True,
            eos_token_id=1, pad_token_id=0, use_cache=False,
        )).eval()


def test_gqa_shapes_and_trainable_count(model):
    shapes = projection_shapes(model, SETTINGS["target_modules"])
    assert len(shapes) == 8
    for i in range(2):
        for name, out_dim in [("q", 16), ("k", 4), ("v", 4), ("o", 16)]:
            assert shapes[f"model.layers.{i}.self_attn.{name}_proj"] == (out_dim, 16)
    base = list(model.parameters())
    wrapped = attach_lora(model, SETTINGS)
    assert all(not p.requires_grad for p in base)
    assert sum(p.numel() for p in wrapped.parameters() if p.requires_grad) == 416
    assert wrapped.get_input_embeddings().weight is wrapped.get_output_embeddings().weight


@pytest.mark.parametrize("key,value", [
    ("rank", 0), ("rank", True), ("alpha", -1), ("dropout", 1), ("dropout", float("nan")),
    ("target_modules", []), ("target_modules", ["q_proj", "q_proj"]), ("target_modules", ["lm_head"]),
])
def test_bad_config_fails_before_injection(model, key, value):
    with pytest.raises(ValueError):
        attach_lora(model, {**SETTINGS, key: value})
    assert not any("lora_" in name for name, _ in model.named_parameters())


def test_missing_projection_fails(model):
    del model.model.layers[1].self_attn.k_proj
    with pytest.raises(ValueError, match="k_proj"):
        attach_lora(model, SETTINGS)


def test_checkpoint_headers(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "model.safetensors"
    save_file({"k_proj.weight": torch.zeros(4, 16)}, path)
    check_checkpoint(path, {"k_proj": (4, 16)})
    for wrong in ({"k_proj": (16, 4)}, {"q_proj": (16, 16)}):
        with pytest.raises(ValueError, match="checkpoint shape"):
            check_checkpoint(path, wrong)


def test_scaled_update_matches_manual_matrix_product(model):
    wrapped = attach_lora(model, SETTINGS).eval()
    layer = wrapped.get_base_model().model.layers[0].self_attn.k_proj
    x = torch.randn(2, 3, 16)
    a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    with torch.no_grad():
        b.fill_(0.1)
        expected = layer.base_layer(x) + 2 * (x @ a.T @ b.T)
        torch.testing.assert_close(layer(x), expected)


def test_initial_identity_and_two_backward_passes(model):
    ids = torch.tensor([[2, 3, 4, 5, 1]])
    labels = torch.tensor([[-100, -100, -100, 5, 1]])
    with torch.no_grad():
        initial = model(input_ids=ids).logits
    base = [(p, p.detach().clone()) for p in model.parameters()]
    wrapped = attach_lora(model, SETTINGS).train()
    a = [p for name, p in wrapped.named_parameters() if ".lora_A." in name]
    b = [p for name, p in wrapped.named_parameters() if ".lora_B." in name]
    assert len(a) == len(b) == 8
    assert all(torch.count_nonzero(p) == 0 for p in b)
    out = wrapped(input_ids=ids).logits
    torch.testing.assert_close(out, initial, rtol=0, atol=0)
    opt = torch.optim.SGD(a + b, lr=0.1)
    sft_loss(out, labels).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a + b)
    assert all(torch.count_nonzero(p.grad) == 0 for p in a)
    assert any(torch.count_nonzero(p.grad) > 0 for p in b)
    assert all(p.grad is None for p, _ in base)
    opt.step()
    opt.zero_grad(set_to_none=True)
    changed = wrapped(input_ids=ids).logits
    assert not torch.equal(changed, initial)
    sft_loss(changed, labels).backward()
    assert any(torch.count_nonzero(p.grad) > 0 for p in a)
    for param, original in base:
        assert param.grad is None and torch.equal(param, original)
