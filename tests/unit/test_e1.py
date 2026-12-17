"""CPU coverage for E1 selection, saved adapters, interruption and validation."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys

import pytest
import torch

from efficient_r1 import cli
from efficient_r1.trainers import e1
from efficient_r1.utils.config import load_config
from scripts.check_sft_resume import tiny_loop


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def stats(accuracy, mixed, perfect=0):
    counts = [500 - mixed - perfect, mixed, 0, 0, perfect]
    return {"questions": 500, "val_sha256": "abc", "greedy": {"accuracy": accuracy},
            "sampled": {"mixed_rate": mixed / 500, "all_correct_rate": perfect / 500,
                        "groups_by_correct_count": counts}}


@pytest.mark.parametrize("accuracy,mixed,perfect,expected", [
    (0.5, 11, 0, "higher_accuracy"), (0.5, 10, 0, "insufficient_mixed_groups"),
    (0.4, 23, 0, "more_mixed_groups"), (0.4, 22, 0, "no_gain"),
    (0.3, 300, 0, "no_gain"), (0.99, 20, 475, "countdown_saturated"),
])
def test_fixed_start_rule(accuracy, mixed, perfect, expected):
    choice = e1.select_start("countdown", stats(0.4, 22), stats(accuracy, mixed, perfect))
    assert choice["reason"] == expected
    assert (choice["choice"] == "M1") == (expected in ("higher_accuracy", "more_mixed_groups"))


def test_protocol_cannot_drift(tmp_path):
    settings = load_config(Path("configs/sft.yaml"))
    baseline = tmp_path / "summary.json"
    baseline.write_text("{}")
    config = e1.resolve(dict(settings, baseline=str(baseline)))
    ev = config["evaluation"]
    m0 = dict(scope="full_val", verifier=e1.VERSION, model={}, seed=ev["train"]["seed"],
              generation=ev["generation"], system_prompt=ev["system_prompt"],
              tasks={t: dict(stats(0.4, 22), val_sha256=ev["data"][t]["val_sha256"])
                     for t in ("countdown", "gsm8k")})
    e1.check_baseline(config, m0, {})
    for change in (dict(scope="smoke"), dict(generation={}), dict(verifier="other"), dict(seed=5)):
        with pytest.raises(ValueError, match="M0"):
            e1.check_baseline(config, dict(m0, **change), {})
    m0["tasks"]["gsm8k"]["questions"] = 499
    with pytest.raises(ValueError, match="gsm8k"):
        e1.check_baseline(config, m0, {})


def test_cli_selects_e1_and_preserves_run_id(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(e1, "run_e1", lambda *args: calls.append(args))
    with monkeypatch.context() as m:
        m.setattr(sys, "argv", ["cli", "train", "--config", "configs/sft.yaml",
                                "--resume", "some-run", "--runs-dir", str(tmp_path)])
        cli.main()
    assert calls == [(load_config(Path("configs/sft.yaml")), tmp_path, "some-run")]


def test_stop_then_continue_without_repeating_updates(tmp_path):
    loop, base = tiny_loop()
    root = tmp_path / "ckpt"
    with pytest.raises(InterruptedError):
        e1._fit(loop, root, base, 100, tmp_path / "first", lambda: True)
    fresh, _ = tiny_loop()
    path = e1._fit(fresh, root, base, 3, tmp_path / "second", lambda: False)
    assert path.name == "step-00000004"
    assert [json.loads(s)["step"] for s in (tmp_path / "second").read_text().splitlines()] == [2, 3, 4]
    assert sorted(p.name for p in root.glob("step-*")) == [
        "step-00000001", "step-00000003", "step-00000004"]
    again, _ = tiny_loop()
    assert e1._fit(again, root, base, 3, tmp_path / "unused", lambda: False) == path
    assert not (tmp_path / "unused").exists()


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "question"

    def __call__(self, text, **kwargs):
        return {"input_ids": [2, 3]}

    def pad(self, batch, **kwargs):
        ids = torch.tensor(batch["input_ids"])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids, **kwargs):
        return "Answer: 5"


def test_reload_then_generate_and_reuse_completed_validation(monkeypatch, tmp_path):
    import transformers
    from scripts import prepare_assets

    loop, base = tiny_loop()
    examples = loop.examples
    baseline = tmp_path / "summary.json"
    old = dict(stats(0.4, 1), questions=1)
    baseline.write_text(json.dumps(dict(run_id="toy", eos_ids=[1], pad_id=0, tasks={"gsm8k": old})))
    config = e1.resolve(dict(load_config(Path("configs/sft.yaml")), baseline=str(baseline)))
    ev = config["evaluation"]
    ev["data"]["gsm8k"]["val_sha256"] = "abc"
    ev["generation"]["max_new_tokens"] = 3
    row = {"task": "gsm8k", "id": "q", "prompt": "How many?", "answer": "5", "solution": "five",
           "split": "val", "difficulty_bin": "unrated", "source_revision": "fixture",
           "metadata": {"source_split": "train", "source_row": 1, "question_truncated": False}}
    monkeypatch.setattr(e1, "validation_data", lambda cfg: {"gsm8k": [row]})
    monkeypatch.setattr(e1, "check_baseline", lambda *args: None)
    monkeypatch.setattr(e1, "_measure", lambda *args: nullcontext())
    monkeypatch.setattr(e1, "_examples", lambda *args: examples)
    # The checkpoint fixture normally trains two epochs. E1 always uses one.
    def new_loop(settings, directory, device, data, pad_id):
        return e1.SFTLoop(tiny_loop()[0].model, data, pad_id, settings["train"])

    monkeypatch.setattr(e1, "_new_loop", new_loop)
    monkeypatch.setattr(prepare_assets, "verify_model",
                        lambda *args: {"files": {"model.safetensors": {"sha256": base}}})
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "fixture")
    for index in range(2):
        attempt = tmp_path / f"attempt-{index}"
        attempt.mkdir()
        result = e1._run_tasks(config, tmp_path, attempt, torch.device("cpu"), lambda: False)
        assert result["training"]["gsm8k"]["supervised_tokens"] == 65
        assert result["training"]["gsm8k"]["steps"] == 2
        assert result["tasks"]["gsm8k"]["questions"] == 1
        assert (attempt / "predictions/gsm8k.jsonl").exists() == (index == 0)
