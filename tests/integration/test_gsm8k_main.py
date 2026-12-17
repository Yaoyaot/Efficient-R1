"""Offline E5 matrix with local numeric answers, real GRPO updates and two Gloo ranks."""

from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from efficient_r1 import cli
from efficient_r1.trainers import countdown_main as protocol, online_loop, pilot
from efficient_r1.utils.checkpoint import read_last
from efficient_r1.utils.config import load_config


CONFIG = Path("configs/gsm8k_main.yaml")


def test_cli_protocol_and_task_identity(monkeypatch):
    args = ["cli", "train", "--config", str(CONFIG), "--resume", "example", "--session-minutes", "0"]
    monkeypatch.setattr(sys, "argv", args)
    with patch.object(pilot, "run_pilot") as run:
        cli.main()
        assert run.call_args.kwargs["session_minutes"] == 0 and run.call_args.kwargs["resume"] == "example"
        config = run.call_args.args[0]
    cfg = protocol.resolve(config)
    assert cfg["scope"] == "gsm8k_main" and cfg["data"]["task"] == "gsm8k"
    assert cfg["methods"] == ["s0", "s3"] and cfg["seeds"] == [123, 2026]
    assert (cfg["train"]["budget"], cfg["interim_tokens"]) == (300000, 150000)
    assert (cfg["data"]["train_size"], cfg["data"]["val_size"]) == (6973, 500)
    assert cfg["manifest"] == "data/gsm8k-v1/manifest.json"
    assert cfg["train_sha256"] == "9eaada014bae58f3c47c91c8846a3d5b6ab04914b575fa9c4aef2f58f29240ea"
    assert cfg["val_sha256"] == "d84a25351eacbe2bc3b53023d5f653acef3d48da0f222025d97958d3f2c728b0"
    with pytest.raises(ValueError, match="unmodified"):
        protocol.resolve(dict(config, data=dict(task="countdown")))
    with pytest.raises(ValueError, match="four allocated"):
        protocol.check_environment(cfg, 2)
    val = [dict(id=str(i)) for i in range(500)]
    expected = sorted(val, key=lambda r: hashlib.sha256(b"271828:gsm8k:" + r["id"].encode()).digest())
    assert protocol.subset(val, cfg["data"]) == expected[:100]
    with pytest.raises(SystemExit) as exc:
        monkeypatch.setattr(sys, "argv", args + ["--set", "train.seed=42"])
        cli.main()
    assert exc.value.code == 2


def test_gsm8k_adapter_selected_without_network(tmp_path):
    cfg = protocol.resolve(load_config(CONFIG))
    asset, = cfg["models"]
    snapshot = {"files": {"model.safetensors": {"sha256": cfg["start"]["base_sha256"]}}}
    with (patch("scripts.prepare_assets.verify_model", return_value=snapshot),
          patch("transformers.AutoTokenizer.from_pretrained") as tok,
          patch("transformers.AutoModelForCausalLM.from_pretrained") as model,
          patch.object(online_loop, "load_m1_pair", return_value=(1, 2)) as load_pair):
        online_loop._load(asset, cfg, torch.device("cpu"), tmp_path)
        assert load_pair.call_args.kwargs["task"] == "gsm8k"
        assert tok.call_args.kwargs["local_files_only"] and model.call_args.kwargs["local_files_only"]


def _write_data(root):
    splits = {}
    for split, n in (("train", 10), ("val", 4)):
        rows = [dict(id=f"{split}-{i}", task="gsm8k", split=split, prompt="What is six plus eight?",
                     answer="14", solution="Private rationale", source_revision="tiny", difficulty_bin="unrated",
                     metadata=dict(source_split="train", source_row=i + (1 if split == "train" else 11),
                                   question_truncated=False)) for i in range(n)]
        path = root / f"{split}.jsonl"
        path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
        splits[split] = dict(file=path.name, count=n, ids=[row["id"] for row in rows],
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # No test or OOD files exist.
    (root / "manifest.json").write_text(json.dumps(dict(task="gsm8k", source_revision="tiny", splits=splits)))
    return splits


def _worker(rank, uri, root, splits):
    from test_grpo_smoke import TinyTokenizer, tiny

    class Tokenizer(TinyTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            assert messages[-1] == {"role": "user", "content": "What is six plus eight?"}
            return messages[-1]["content"]

        def pad(self, inputs, **kwargs):
            ids = torch.tensor(inputs["input_ids"])
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

        def decode(self, ids, **kwargs):
            return "Answer: 14.0" if ids and ids[0] % 2 else "Answer: 13"

    def load(*args):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            policy, ref, _, _ = tiny()
        return policy, ref, Tokenizer()

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        cfg = protocol.resolve(load_config(CONFIG))
        cfg["manifest"] = str(root / "manifest.json")
        for split, info in splits.items():
            cfg[split + "_sha256"] = info["sha256"]
            cfg["data"][split + "_size"] = info["count"]
        cfg["generation"]["max_new_tokens"] = cfg["eval_generation"]["max_new_tokens"] = 4
        cfg["sampler"]["difficulty"]["warmup_rounds"] = 1
        cfg["train"]["budget"] = 145
        cfg.update(checkpoint_every=2, interim_tokens=40)
        cfg["data"]["interim_val_size"] = 2
        runs = root / "runs"

        def expired(deadline):
            return any(runs.glob("*/s3-s123/rank-0/interim.json"))

        with patch.object(pilot, "_load", side_effect=load):
            with patch.object(pilot, "_expired", side_effect=expired):
                pilot._worker(cfg, runs, torch.device("cpu"))
            run, = runs.iterdir()
            assert not (run / "summary.json").exists()
            baseline = (run / "baseline.json").read_bytes()
            warmup = (run / "warmup.json").read_bytes()
            pilot._worker(cfg, runs, torch.device("cpu"), resume=run.name, session_minutes=0)
            assert baseline == (run / "baseline.json").read_bytes()
            assert warmup == (run / "warmup.json").read_bytes()
    finally:
        dist.destroy_process_group()


def test_gsm8k_four_arms_and_resume(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "unit"))
    monkeypatch.setenv("WORLD_SIZE", "2")
    index = tmp_path / "init"
    uri = "file:///" + index.as_posix() if os.name == "nt" else index.as_uri()
    splits = _write_data(tmp_path)
    mp.spawn(_worker, args=(uri, tmp_path, splits), nprocs=2, join=True)
    run, = (tmp_path / "runs").iterdir()
    r = json.loads((run / "summary.json").read_bytes())
    assert r["scope"] == "gsm8k_main" and r["session_minutes_history"] == [110, 0]
    assert r["initial_adapter_sha256"] == "7b03d620749adb53d065c21dacabe5f5a01a4856477107d0f0e7b2080e871b66"
    assert list(r["methods"]) == ["s0-s123", "s3-s123", "s0-s2026", "s3-s2026"]
    assert all(p["questions"] == 4 and p["draws"] == 2000 for p in r["paired_greedy"].values())
    w = r["warmup"]
    assert w["arm"] == "s0-s123" and w["rounds"] == 1 and w["generated_tokens"] <= 32
    assert w["estimated_remaining_train_s"] == pytest.approx((580 - w["generated_tokens"]) / w["generated_tokens_per_second"])
    assert w["estimated_remaining_validation_s"] == pytest.approx(6 * r["baseline"]["seconds"])
    eval_tokens = sum(r["baseline"][m]["generated_tokens"] for m in ("greedy", "sampled"))
    for key, arm in r["methods"].items():
        _, checkpoint = read_last(run / key)
        assert checkpoint["identity"]["prompt_ids"] == splits["train"]["ids"]
        assert checkpoint["identity"]["reference_sha256"] == r["initial_adapter_sha256"]
        assert arm["stop_reason"] == "budget" and arm["changed_steps"] > 0
        assert arm["budget_generated_tokens"] + arm["remaining"] == 145 and 0 <= arm["remaining"] < 32
        assert arm["train_tokens"] == 2 * arm["budget_generated_tokens"]
        assert arm["evaluation"]["interim"]["questions"] == 2 and arm["evaluation"]["after"]["questions"] == 4
        assert 40 <= arm["interim_tokens"] < 72
        assert arm["mixed_groups"] == arm["trained_mixed_groups"] > 0
        assert arm["evaluation"]["after"]["greedy"]["format_rate"] == 1
        eval_tokens += arm["eval_tokens"]
    assert r["totals"]["eval_tokens"] == eval_tokens
    assert r["totals"]["budget_generated_tokens"] + r["totals"]["remaining"] == 580
