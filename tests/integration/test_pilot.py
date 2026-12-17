"""Two offline Gloo ranks, real tiny Qwen2/LoRA, no external data or GPUs."""

from datetime import timedelta
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from efficient_r1.trainers import pilot
from efficient_r1.trainers.pilot_report import _paired_greedy
from efficient_r1.utils.config import load_config


def _config():
    return pilot.resolve(load_config(Path("configs/pilot.yaml")))


def _worker(rank, uri, root):
    from test_grpo_smoke import TinyTokenizer, tiny

    class Tokenizer(TinyTokenizer):
        def pad(self, inputs, **kwargs):
            ids = torch.tensor(inputs["input_ids"])
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

    def load(*args):
        policy, ref, _, _ = tiny()
        return policy, ref, Tokenizer()

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        cfg = _config()
        cfg["generation"]["max_new_tokens"] = cfg["eval_generation"]["max_new_tokens"] = 4
        cfg["sampler"]["difficulty"]["warmup_rounds"] = 1
        cfg["train"].update(rounds=4, budget=150)
        cfg["checkpoint_every"] = 2
        rows = tiny()[2]
        val = [dict(r, split="val", id="v" + r["id"]) for r in rows[:4]]
        with patch.object(pilot, "_load", side_effect=load), patch.object(pilot, "_data", return_value=(rows, val)):
            def run(folder, **kwargs):
                pilot._worker(cfg, root / folder, torch.device("cpu"), **kwargs)

            run("pair")
            cfg["sampler"]["name"] = "s3"
            run("split", stop_after=2)
            run("split", resume=next((root / "split").iterdir()).name)
            cfg["sampler"]["name"] = "s2"
            cfg["train"]["budget"] = 32
            run("s2")
            cfg["sampler"]["name"] = "s1"
            cfg["train"]["budget"] = 400
            with patch.object(Tokenizer, "decode", return_value="Answer: 2+3+4"):
                run("s1", stop_after=1)
                run("s1", resume=next((root / "s1").iterdir()).name)

            cfg = pilot.resolve(load_config(Path("configs/pilot_200k.yaml")))
            cfg["generation"]["max_new_tokens"] = cfg["eval_generation"]["max_new_tokens"] = 4
            cfg["data"]["val_size"] = len(val)
            cfg["train"]["budget"] = 110
            cfg["sampler"]["difficulty"]["warmup_rounds"] = 1
            run("uninterrupted")

            def expired(deadline):
                assert deadline is not None
                return any((root / "timed").glob("*/s3/ledger.jsonl"))

            with patch.object(pilot, "_expired", side_effect=expired):
                run("timed")
            timed, = (root / "timed").iterdir()
            assert (timed / "s0/summary.json").exists() and not (timed / "summary.json").exists()
            run("timed", resume=timed.name)
    finally:
        dist.destroy_process_group()


def test_paired_calibration_resume_and_all_ledgers(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "unit"))
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    index = tmp_path / "init"
    uri = "file:///" + index.as_posix() if os.name == "nt" else index.as_uri()
    mp.spawn(_worker, args=(uri, tmp_path), nprocs=2, join=True)

    def result(folder):
        path, = (tmp_path / folder).iterdir()
        summary = json.loads((path / "summary.json").read_bytes())
        assert summary["status"] == "REVIEW" and not summary["frozen"]
        return path, summary["methods"]

    pair, arms = result("pair")
    split, resumed = result("split")
    assert arms["s3"]["post_warmup_updates"] == 6
    assert arms["s3"]["eval_tokens"] > 0
    assert arms["s0"]["evaluation"]["before"]["greedy"] == arms["s3"]["evaluation"]["before"]["greedy"]
    assert arms["s3"]["final_adapter_sha256"] == resumed["s3"]["final_adapter_sha256"]
    assert (pair / "s3/ledger.jsonl").read_bytes() == (split / "s3/ledger.jsonl").read_bytes()
    for rank in range(2):
        for key in ("steps.jsonl", "samples.jsonl", "after.json"):
            relative = f"s3/rank-{rank}/{key}"
            assert (pair / relative).read_bytes() == (split / relative).read_bytes()
    s2 = result("s2")[1]["s2"]
    assert s2["stop_reason"] == "budget" and s2["rounds"] == 1
    s1 = result("s1")[1]["s1"]
    assert s1["steps"] == s1["train_tokens"] == 0
    assert s1["groups"] > 2 * s1["rounds"]
    assert s1["budget_generated_tokens"] == s1["discarded_tokens"] > 0
    timed, results = result("timed")
    reference, uninterrupted = result("uninterrupted")
    report = json.loads((timed / "summary.json").read_bytes())
    assert report["scope"] == "budget_pilot" and report["paired_greedy"]["questions"] == 4
    assert (timed / "s3/rank-0/pause-1.json").is_file()
    for method, arm in results.items():
        assert arm["stop_reason"] == "budget" and 0 <= arm["remaining"] < 32
        assert arm["budget_generated_tokens"] + arm["remaining"] == 110
        assert arm["training_by_bin"]["tiny"]["tokens"] == arm["budget_generated_tokens"]
        assert arm["sampling_old_abs_max"] >= arm["sampling_old_abs_p99"] >= 0
        assert arm["final_adapter_sha256"] == uninterrupted[method]["final_adapter_sha256"]
        assert (timed / method / "ledger.jsonl").read_bytes() == (reference / method / "ledger.jsonl").read_bytes()
    log = pair / "s3/rank-0/samples.jsonl"
    log.write_bytes(log.read_bytes().split(b"\n", 1)[1])
    with pytest.raises(RuntimeError, match="Missing charged sample"):
        pilot.audit(pair / "s3", dict(_config(), world_size=2))


def test_pairing_by_id_and_single_seed_interval():
    result = _paired_greedy({"b": True, "a": False}, {"a": True, "b": True}, 42)
    assert (result["s3_only"], result["s0_only"], result["s3_minus_s0"]) == (1, 0, .5)
    assert result["question_ci95"] == [0., 1.]
    with pytest.raises(ValueError, match="IDs differ"):
        _paired_greedy({"a": True}, {"b": True}, 42)


def test_distinct_budget_protocol():
    small = load_config(Path("configs/pilot.yaml"))
    small["train"]["budget"] = 200000
    with pytest.raises(ValueError, match="calibration"):
        pilot.resolve(small)
    full = load_config(Path("configs/pilot_200k.yaml"))
    assert "rounds" not in pilot.resolve(full)["train"]
    full["train"]["rounds"] = 45
    with pytest.raises(ValueError, match="round cap"):
        pilot.resolve(full)


def test_pinned_train_val_only(tmp_path, monkeypatch):
    cfg = _config()
    cfg["data"].update(train_size=4, val_size=2)
    cfg["manifest"] = str(tmp_path / "manifest.json")
    splits = {s: {"sha256": cfg[s + "_sha256"]} for s in ("train", "val")}
    Path(cfg["manifest"]).write_text(json.dumps(dict(task="countdown", splits=splits)))
    calls = []

    def read(path, split):
        calls.append(split)
        return [dict(split=split, id=str(i)) for i in range(10)]

    monkeypatch.setattr(pilot, "read_split", read)
    rows = pilot._data(cfg)
    cfg["train"]["seed"] += 1
    assert pilot._data(cfg) == rows and calls == ["train", "val"] * 2
    cfg["val_sha256"] = "changed"
    with pytest.raises(ValueError, match="Unpinned val"):
        pilot._data(cfg)
