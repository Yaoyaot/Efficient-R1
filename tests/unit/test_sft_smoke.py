"""Exercise the smoke safeguards on CPU. No real weights or CUDA needed."""

import json
from pathlib import Path
import sys

import pytest
import torch

from efficient_r1.data.sft import SFTExample
from scripts import smoke_sft as smoke


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


@pytest.mark.parametrize("micro,accumulation", [(None, 8), (1, 16), (2, 8)])
def test_preserve_effective_batch(micro, accumulation):
    cfg = smoke.smoke_config(micro)
    assert cfg["train"]["accumulation_steps"] == accumulation
    assert cfg["train"]["microbatch_size"] * accumulation == 16
    assert cfg["steps_per_task"] == 2


def test_reject_unbounded_config(monkeypatch):
    with pytest.raises(ValueError, match="microbatch"):
        smoke.smoke_config(4)
    original = smoke.read_yaml_mapping

    def extra_epoch(path):
        settings = original(path)
        if path.name == "sft_loop.yaml":
            settings["epochs"] = 2
        return settings

    monkeypatch.setattr(smoke, "read_yaml_mapping", extra_epoch)
    with pytest.raises(ValueError, match="one epoch"):
        smoke.smoke_config(None)


def test_only_pinned_train_and_longest_selection(tmp_path, monkeypatch):
    cfg = smoke.smoke_config(None)
    spec = cfg["evaluation"]["data"]["countdown"]
    path = tmp_path / "manifest.json"
    spec["manifest"] = str(path)
    digest = cfg["mask"]["train_sha256"]["countdown"]
    path.write_text(json.dumps({"task": "countdown", "splits": {"train": {"sha256": digest}}}))
    rows = [SFTExample(f"q{i:02}", (2,) * (5 + i // 2), 2) for i in reversed(range(38))]

    def read(manifest, split):
        assert manifest == path and split == "train"
        return rows

    monkeypatch.setattr(smoke, "read_split", read)
    monkeypatch.setattr(smoke, "encode_sft", lambda row, *args, **kwargs: row)
    selected = smoke.longest_train("countdown", cfg, None)
    assert len(selected) == 32
    assert [x.question_id for x in selected[:2]] == ["q36", "q37"]
    assert [x.question_id for x in selected[-2:]] == ["q06", "q07"]
    rows.clear()
    with pytest.raises(ValueError, match="insufficient"):
        smoke.longest_train("countdown", cfg, None)
    cfg["mask"]["train_sha256"]["countdown"] = "different"
    with pytest.raises(ValueError, match="unexpected training manifest"):
        smoke.longest_train("countdown", cfg, None)


def test_local_bf16_loading_and_two_updates(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = smoke.smoke_config(None)
    num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(19)
            model = Qwen2ForCausalLM(Qwen2Config(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
                eos_token_id=1, pad_token_id=0, use_cache=False,
            ))
            model.save_pretrained(tmp_path, safe_serialization=True)
            weights = tmp_path / "model.safetensors"
            initial = weights.read_bytes()
            adapted = smoke.load_adapter_model(tmp_path, torch.device("cpu"), cfg["adapter"]["lora"])
            assert adapted.get_input_embeddings().weight.dtype == torch.bfloat16
            assert all(p.dtype == torch.float32 for p in adapted.parameters() if p.requires_grad)
            # Match the CPU loop's FP32 path after independently checking BF16 loading.
            adapted.float()
            frozen = [(p, p.detach().clone()) for p in adapted.parameters() if not p.requires_grad]
            examples = [SFTExample(str(i), (2, 3 + i, 38, 40, 1), 3) for i in range(32)]
            steps = smoke.check_updates(adapted, examples, 0, cfg["train"])
            assert [s["supervised_tokens"] for s in steps] == [32, 32]
            assert [s["step"] for s in steps] == [1, 2]
            assert all(s["adapter_delta_l2"] > 0 for s in steps)
            assert all(torch.equal(p, ref) for p, ref in frozen)
            assert weights.read_bytes() == initial
    finally:
        torch.set_num_threads(num_threads)


@pytest.mark.parametrize("n", [31, 33])
def test_unexpected_dataset_size_rejected(n):
    rows = [SFTExample(str(i), (2, 3, 1), 1) for i in range(n)]
    with pytest.raises(ValueError, match="two complete"):
        smoke.check_updates(torch.nn.Linear(3, 3), rows, 0, smoke.smoke_config(None)["train"])


def test_no_update_fails(monkeypatch):
    rows = [SFTExample(str(i), (2, 3, 1), 1) for i in range(32)]
    monkeypatch.setattr(smoke.SFTLoop, "run", lambda self: iter([{"step": 1, "grad_norm_before_clip": 1.}]))
    with pytest.raises(FloatingPointError, match="Invalid LoRA update"):
        smoke.check_updates(torch.nn.Linear(3, 3), rows, 0, smoke.smoke_config(None)["train"])


def test_cpu_refuses_gpu_smoke_and_records_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_sft"])
    monkeypatch.setattr(smoke, "create_run", lambda root, cfg: tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="allocated CUDA"):
        smoke.main()
    report = json.loads((tmp_path / "report.json").read_bytes())
    assert report["status"] == "FAILED" and report["stage"] == "device"
    assert report["tasks"] == {}
