"""Two real Gloo workers, a process restart, and a fixed tiny Qwen2/LoRA workload."""

from datetime import timedelta
import json
import os
from pathlib import Path
import random
import shutil
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from efficient_r1.trainers import ddp
from efficient_r1.utils.checkpoint import read_last
from efficient_r1.utils.config import load_config
from scripts.check_grpo_resume import compare


def _worker(rank, uri, root, restart):
    from test_grpo_smoke import TinyTokenizer, tiny

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        class TestTokenizer(TinyTokenizer):
            def decode(self, ids, **kwargs):
                # Advance both host streams to catch a restart that only restores torch.
                random.random()
                np.random.random()
                return super().decode(ids, **kwargs)

        def load(*args):
            policy, ref, _, _ = tiny()
            return policy, ref, TestTokenizer()

        config = ddp.resolve(load_config(Path("configs/grpo_resume.yaml")))
        config["generation"]["max_new_tokens"] = 4
        draw = [dict(tiny_row, id=str(i)) for i, tiny_row in enumerate(tiny()[2] * 2)]
        device = torch.device("cpu")
        with patch.object(ddp, "_load", side_effect=load), patch.object(ddp, "training_rows", return_value=draw):
            if not restart:
                ddp._worker(config, root / "continuous", device)
                ddp._worker(config, root / "split", device, stop_after=5)
            else:
                (run,) = (root / "split").iterdir()
                with pytest.raises(ValueError, match="identical configuration"):
                    ddp._worker(dict(config, checkpoint_every=3), root / "split", device, resume=run.name)
                with pytest.raises(ValueError, match="Log prefix"):
                    ddp._worker(config, root / "damaged", device, resume=run.name)
                ddp._worker(config, root / "split", device, resume=run.name)
    finally:
        dist.destroy_process_group()


def _spawn(tmp_path, restart):
    path = tmp_path / ("restart" if restart else "initial")
    uri = "file:///" + path.as_posix() if os.name == "nt" else path.as_uri()
    mp.spawn(_worker, args=(uri, tmp_path, restart), nprocs=2, join=True)


def _lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_grpo_restore_across_processes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "unit"))
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    _spawn(tmp_path, False)
    (control,) = (tmp_path / "continuous").iterdir()
    (split,) = (tmp_path / "split").iterdir()
    assert not (split / "summary.json").exists()
    start, first = read_last(split)
    assert first["round"] == 5 and first["cursor"]["global_step"] == 10
    assert first["cursor"]["next_prompt"] == 10 and len(first["ranks"]) == 2
    assert first["cursor"]["budget_generated_tokens"] == _lines(control / "global_steps.jsonl")[9]["budget_generated_tokens"]
    before = {p: p.read_bytes() for p in split.glob("rank-*/*.jsonl")}
    damaged = tmp_path / "damaged" / split.name
    shutil.copytree(split, damaged)
    for log in damaged.glob("rank-*/steps.jsonl"):
        with log.open("ab") as f:
            f.write(b"uncommitted")
    _spawn(tmp_path, True)
    assert all(p.read_bytes().endswith(b"uncommitted") for p in damaged.glob("rank-*/steps.jsonl"))
    assert len(before) == 4 and all(p.read_bytes().startswith(b) for p, b in before.items())
    last, manifest = read_last(split)
    assert last != start and start.is_dir()
    assert manifest["round"] == 10 and manifest["cursor"]["policy_version"] == 20
    assert manifest["cursor"]["next_prompt"] == 20
    a, b = [json.loads((d / "summary.json").read_bytes()) for d in (control, split)]
    assert b["restored_round"] == 5 and a["status"] == b["status"] == "PASS"
    for key in ("final_adapter_sha256", "steps", "budget_generated_tokens", "train_tokens",
                "changed_steps", "mixed_groups", "correct", "completions"):
        assert a[key] == b[key], key
    assert b["budget_generated_tokens"] * 2 == b["train_tokens"] and b["changed_steps"] > 0
    agreement = compare(control, split)
    assert agreement["rng_exact"] and agreement["adapter_bitwise_equal"]
    assert max(agreement["max_abs_error"].values()) == 0.
    for rank in range(2):
        rel = f"rank-{rank}/samples.jsonl"
        left, right = [_lines(d / rel) for d in (control, split)]
        assert len(left) == len(right) == 10
        for x, y in zip(left, right):
            for key in ("prompt_id", "completions", "advantages", "rollout_version"):
                assert x[key] == y[key]
    for x, y in zip(_lines(control / "global_steps.jsonl"), _lines(split / "global_steps.jsonl"), strict=True):
        assert {k: v for k, v in x.items() if k != "run_id"} == {k: v for k, v in y.items() if k != "run_id"}
    print("resume_exact", b["steps"], b["budget_generated_tokens"], b["train_tokens"], b["final_adapter_sha256"])
    # Corrupt only a disposable test artifact after verifying the successful path.
    with (last / "training.pt").open("ab") as stream:
        stream.write(b"damage")
    with pytest.raises(ValueError, match="SHA256 mismatch: training"):
        read_last(split)
