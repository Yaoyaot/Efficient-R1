"""Offline E6 tests. Exercise the real optimizer, replay and Gloo synchronization."""

from datetime import timedelta
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from efficient_r1.trainers import profile
from efficient_r1.trainers.profile_report import compare, summarize
from efficient_r1.utils.config import load_config


def _cfg():
    cfg = profile.resolve(load_config(Path("configs/profile.yaml")))
    cfg.update(warmup_rounds=1, measured_rounds=2)
    cfg["train"]["rounds"] = 3
    cfg["generation"]["max_new_tokens"] = 4
    return cfg


def _run(root, case, cfg):
    from test_grpo_smoke import TinyTokenizer, tiny

    def load(*args):
        actor, ref, _, _ = tiny()
        return actor, ref, TinyTokenizer()

    example = tiny()[2][0]
    rows = [dict(example, id=str(i)) for i in range(cfg["train"]["rounds"] * 4)]
    with patch.object(profile, "_load", side_effect=load), patch.object(profile, "training_rows", return_value=rows):
        profile.worker(cfg, root, case, torch.device("cpu"))


def _worker(rank, uri, root, size, cfg):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=size,
                            timeout=timedelta(seconds=120))
    try:
        _run(root, f"scale-{size}", cfg)
    finally:
        dist.destroy_process_group()


def _suite(root, cfg, sizes):
    results = {}
    for size in sizes:
        case = f"scale-{size}"
        (root / case).mkdir()
        if size == 1:
            _run(root, case, cfg)
        else:
            path = root / f"control-{size}"
            uri = "file:///" + path.as_posix() if os.name == "nt" else path.as_uri()
            mp.spawn(_worker, args=(uri, root, size, cfg), nprocs=size, join=True)
        results[case] = summarize(root / case, cfg, size)
    for case in ("lora-plain", "lora-gc", "full-plain", "full-gc"):
        (root / case).mkdir()
        _run(root, case, cfg)
        results[case] = summarize(root / case, cfg, 1)
    compare(results)
    return results


def test_e6_same_actions_and_gradients(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "unit"))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            results = _suite(tmp_path, _cfg(), [1, 2])
    finally:
        torch.set_num_threads(previous)
    base, two = results["scale-1"], results["scale-2"]
    assert two["generated_tokens"] == base["generated_tokens"] < base["generated_including_warmup"]
    assert two["train_tokens"] == 2 * base["generated_tokens"] and two["steps"] == 4
    assert two["parallel_efficiency"] == pytest.approx(base["wall_s"] / two["wall_s"] / 2)
    assert two["rollout_tokens_per_second"] > two["e2e_tokens_per_second"]
    for label in ("lora", "full"):
        assert results[label+"-gc"]["grad_norms"] == pytest.approx(results[label+"-plain"]["grad_norms"])
        assert max(results[label+"-gc"]["grad_norms"]) > 0
    assert results["lora-plain"]["ranks"][0]["trainable_parameters"] < results["full-plain"]["ranks"][0]["trainable_parameters"]
    two["workload_sha256"] = "different"
    with pytest.raises(RuntimeError, match="Scaling examples"):
        compare(results)


def test_critical_path_not_average_worker_speed(tmp_path):
    cfg = _cfg()
    path = tmp_path / "scale-2"
    path.mkdir()
    for rank in range(2):
        meta = dict(rank=rank, world_size=2, case=path.name, stage="complete",
                    generated_including_warmup=30, trainable_parameters=2)
        (path / f"rank-{rank}.json").write_text(json.dumps(meta))
        with (path / f"rank-{rank}.jsonl").open("w") as f:
            for i, wall in enumerate(([50, 4, 3], [60, 2, 6])[rank], 1):
                update = dict(global_valid_tokens=20, valid_tokens=10, denominator=16,
                              loss=0.1, adapter_delta_l2=.1)
                row = dict(round=i, groups={f"{rank}a":"a", f"{rank}b":"b"}, generated=10, padded_width=6,
                           wall_s=wall, generate_s=wall/2, score_s=wall/4, update_s=wall/4,
                           updates=[update, update])
                print(json.dumps(row), file=f)
    result = summarize(path, cfg, 2)
    assert result["wall_s"] == 10 and result["generated_tokens"] == 40
    assert result["rollout_tokens_per_second"] == 8 and result["e2e_tokens_per_second"] == 4


def test_short_profiling_rejected():
    cfg = load_config(Path("configs/profile.yaml"))
    with pytest.raises(ValueError, match="20 measured"):
        profile.resolve(dict(cfg, measured_rounds=19))


def test_launcher_preserves_oom_and_stops(tmp_path, monkeypatch):
    from scripts import profile_ddp

    def failed(root, case, size):
        assert case == "scale-1" and size == 1
        (root / case).mkdir()
        (root / case / "failure-0.json").write_text(json.dumps(
            dict(rank=0, error="OutOfMemoryError", stage="generate", round=1)))
        return 1

    monkeypatch.setattr(profile_ddp, "RUNS", tmp_path)
    monkeypatch.setattr(profile_ddp, "_launch", failed)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: True)
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 21, 5))
    with pytest.raises(RuntimeError, match="scale-1 exited"):
        profile_ddp.run(Path("configs/profile.yaml"))
    report = json.loads(next(tmp_path.glob("*/report.json")).read_bytes())
    assert report["status"] == "OOM" and report["failures"][0]["stage"] == "generate"
    assert list(report["launches"]) == ["scale-1"] and not report["cases"]
