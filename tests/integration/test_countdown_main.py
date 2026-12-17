"""E4 with two Gloo ranks, tiny local Qwen2 adapters and synthetic train/val."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from efficient_r1 import cli
from efficient_r1.trainers import countdown_main as main, pilot
from efficient_r1.utils import logging
from efficient_r1.utils.config import load_config, read_yaml_mapping


def _config():
    return main.resolve(load_config(Path("configs/countdown_main.yaml")))


@pytest.mark.parametrize("value", [None, 0, 240])
def test_session_cli(value, monkeypatch):
    args = ["cli", "train", "--config", "configs/countdown_main.yaml", "--resume", "example"]
    if value is not None:
        args.extend(["--session-minutes", str(value)])
    monkeypatch.setattr(sys, "argv", args)
    with patch.object(pilot, "run_pilot") as run:
        cli.main()
        assert run.call_args.kwargs["session_minutes"] == value
        assert run.call_args.kwargs["resume"] == "example"


@pytest.mark.parametrize("config,value", [("countdown_main", "-1"), ("countdown_main", "0.1"), ("pilot", "0")])
def test_session_cli_rejects_invalid_args(config, value, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cli", "train", "--config", f"configs/{config}.yaml",
                                     "--session-minutes", value])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2 and "--session-minutes" in capsys.readouterr().err


def test_only_released_e4_transition_can_resume(tmp_path):
    hashes = read_yaml_mapping(Path("configs/e4_session_compat.yaml"))
    cfg = _config()
    with patch.object(logging, "_source_hash", return_value=hashes["original"]):
        old = logging.create_run(tmp_path, cfg)
        other = logging.create_run(tmp_path, load_config(Path("configs/pilot.yaml")))
    with patch.object(logging, "_source_hash", return_value=hashes["updated"]):
        assert logging.open_run(tmp_path, old.name) == cfg
        with pytest.raises(ValueError, match="Source"):
            logging.open_run(tmp_path, other.name)
    with patch.object(logging, "_source_hash", return_value="a" * 64):
        with pytest.raises(ValueError, match="Source"):
            logging.open_run(tmp_path, old.name)


def test_frozen_plan_manifest_and_subset(tmp_path, monkeypatch):
    cfg = _config()
    assert cfg["seeds"] == [123, 2026] and cfg["methods"] == ["s0", "s1", "s2", "s3"]
    assert cfg["train"]["budget"] == 150000 and cfg["interim_tokens"] == 75000
    assert cfg["data"]["train_size"] == 5000 and cfg["data"]["val_size"] == 500
    with pytest.raises(ValueError, match="four allocated"):
        main.check_environment(cfg, 2)
    cfg["manifest"] = str(tmp_path / "manifest.json")
    splits = {s: {"sha256": cfg[s + "_sha256"]} for s in ("train", "val")}
    Path(cfg["manifest"]).write_text(json.dumps(dict(task="countdown", splits=splits)))

    def read(path, split):
        assert split in splits
        return [dict(id=str(i)) for i in range(cfg["data"][split + "_size"])]

    monkeypatch.setattr(pilot, "read_split", read)
    rows, val = pilot._data(cfg)
    assert rows == read(None, "train") and val == read(None, "val")
    expected = sorted(val, key=lambda r: hashlib.sha256(b"271828:countdown:" + r["id"].encode()).digest())
    assert main.subset(val[::-1], cfg["data"]) == expected[:100]
    with pytest.raises(ValueError, match="Frozen input"):
        main.resolve(dict(protocol=cfg["manifest"]))
    with pytest.raises(ValueError, match="unmodified"):
        main.resolve(dict(load_config(Path("configs/countdown_main.yaml")), train=dict(seed=42)))


def test_auc_interpolation_and_cost_floor():
    assert main.auc([(0, 0.), (10, 1.), (30, 0.)], 20) == 12.5
    with pytest.raises(ValueError, match="Outside"):
        main.auc([(0, 0.), (10, 1.)], 11)
    cfg = _config()
    ledger = [dict(round=i, sampler_stats=dict(groups={"x": dict(mode=m, gap=g, estimated_cost=c)}))
              for i, m, g, c in [(20, "warmup", None, 5), (21, "exploit", 1, 16),
                                  (22, "explore", None, 2), (23, "exploit", 2, 16.1)]]
    stats = main._diagnostics(ledger, "s3", cfg)
    assert stats["history_rate"] == stats["cost_floor_rate"] == .5
    assert stats["post_warmup_exploit_groups"] == 2


def _worker(rank, uri, root):
    from test_grpo_smoke import TinyTokenizer, tiny

    class Tokenizer(TinyTokenizer):
        def pad(self, inputs, **kwargs):
            ids = torch.tensor(inputs["input_ids"])
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

    def load(*args):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            policy, ref, _, _ = tiny()
        return policy, ref, Tokenizer()

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        cfg = _config()
        cfg["generation"]["max_new_tokens"] = cfg["eval_generation"]["max_new_tokens"] = 4
        cfg["sampler"]["difficulty"]["warmup_rounds"] = 1
        cfg["train"]["budget"] = 145
        cfg.update(checkpoint_every=2, interim_tokens=40)
        rows = tiny()[2]
        val = [dict(r, split="val", id="v" + r["id"]) for r in rows[:4]]
        cfg["data"].update(train_size=len(rows), val_size=len(val), interim_val_size=2)

        def expired(deadline):
            assert start + 110 * 60 <= deadline <= perf_counter() + 110 * 60
            return any(root.glob("*/s3-s123/rank-0/interim.json"))

        with patch.object(pilot, "_load", side_effect=load), patch.object(pilot, "_data", return_value=(rows, val)):
            with patch.object(pilot, "_expired", side_effect=expired):
                start = perf_counter()
                pilot._worker(cfg, root, torch.device("cpu"))
            run, = root.iterdir()
            paused = json.loads((run / "session-001.json").read_bytes())
            assert paused["status"] == "PAUSED" and len(paused["completed"]) == 3
            assert paused["session_minutes"] == 110
            assert paused["cursor"]["budget_generated_tokens"] >= 40
            assert not (run / "summary.json").exists()

            def expired_at_end(deadline):
                assert start + 240 * 60 <= deadline <= perf_counter() + 240 * 60
                ledger = run / "s2-s2026/ledger.jsonl"
                return ledger.exists() and any(json.loads(r)["remaining"] < 32 for r in ledger.read_bytes().splitlines())

            with patch.object(pilot, "_expired", side_effect=expired_at_end), patch.object(
                    pilot, "_validate", wraps=pilot._validate) as validate:
                start = perf_counter()
                pilot._worker(cfg, root, torch.device("cpu"), resume=run.name, session_minutes=240)
                assert [x.args[6] for x in validate.call_args_list].count("interim") == 3
                assert all(x.args[6] != "before" for x in validate.call_args_list)
            arm = run / "s2-s2026"
            assert not (arm / "summary.json").exists()
            charged = (arm / "ledger.jsonl").read_bytes()
            with patch.object(pilot, "_expired", wraps=pilot._expired) as timer, patch.object(
                    pilot, "_validate", wraps=pilot._validate) as validate:
                pilot._worker(cfg, root, torch.device("cpu"), resume=run.name, session_minutes=0)
                assert timer.called and all(c.args == (None,) for c in timer.call_args_list)
                assert [x.args[6] for x in validate.call_args_list] == ["after", "interim", "after"]
                assert (arm / "ledger.jsonl").read_bytes() == charged
    finally:
        dist.destroy_process_group()


def test_eight_arms_pause_and_resume(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "unit"))
    monkeypatch.setenv("WORLD_SIZE", "2")
    index = tmp_path / "init"
    uri = "file:///" + index.as_posix() if os.name == "nt" else index.as_uri()
    root = tmp_path / "runs"
    mp.spawn(_worker, args=(uri, root), nprocs=2, join=True)
    run, = root.iterdir()
    report = json.loads((run / "summary.json").read_bytes())
    assert report["session_minutes_history"] == [110, 240, 0]
    assert report["session_minutes"] == report["session"]["session_minutes"] == 0
    assert logging.open_run(root, run.name)["session_minutes"] == 110
    assert len(list(run.glob("*/rank-*/before.json"))) == 2
    assert len(list(run.glob("*/checkpoints/last.json"))) == 8
    assert set(report["paired_greedy"]) == {"123", "2026"}
    assert all(x["draws"] == 2000 and x["questions"] == 4 for x in report["paired_greedy"].values())
    assert report["session"]["gpu_hours"] is None and len(report["session"]["completed"]) == 8
    arms = report["methods"]
    assert report["common_steps"] == min(a["steps"] for a in arms.values())
    assert set(report["by_method"]) == {"s0", "s1", "s2", "s3"}
    assert report["auc_interval_tokens"] == [0, min(a["budget_generated_tokens"] for a in arms.values())]
    tokens = sum(report["baseline"][m]["generated_tokens"] for m in ("greedy", "sampled"))
    for key, arm in arms.items():
        assert key == f"{arm['method']}-s{arm['seed']}"
        assert arm["evaluation"]["interim"]["questions"] == 2
        assert arm["evaluation"]["after"]["questions"] == 4
        assert arm["budget_generated_tokens"] + arm["remaining"] == 145
        assert arm["train_tokens"] == 2 * arm["accepted_tokens"] and 0 <= arm["remaining"] < 32
        if report["common_steps"]:
            assert arm["at_common_steps"]["policy_step"] == report["common_steps"]
        assert arm["trained_mixed_groups"] <= arm["mixed_groups"]
        if arm["method"] == "s1":
            assert arm["trained_mixed_groups"] == arm["accepted_groups"]
        else:
            assert arm["trained_mixed_groups"] == arm["mixed_groups"]
        assert 40 <= arm["interim_tokens"] < arm["budget_generated_tokens"]
        assert 0 <= arm["normalized_auc"] <= 1
        tokens += arm["eval_tokens"]
    assert report["totals"]["eval_tokens"] == tokens
