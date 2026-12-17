"""Two Gloo ranks exercise the real S3 checkpoints and the stage 7 verifier offline."""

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
from scripts import reproduce_smoke as smoke


def test_install_evidence(tmp_path, monkeypatch):
    lock = tmp_path / "requirements.lock.txt"
    lock.write_text("demo==1 --hash=sha256:abc\n")
    monkeypatch.setattr(smoke, "LOCK", lock)
    monkeypatch.setattr(smoke, "LOCK_SHA", smoke.digest(lock))
    report = tmp_path / "installed.json"
    info = dict(url="file:///demo.whl", archive_info={"hashes": {"sha256": "abc"}})
    report.write_text(json.dumps(dict(install=[dict(download_info=info)])))
    assert smoke.installation(tmp_path) == 1
    info["url"] = "https://example.invalid/demo.whl"
    report.write_text(json.dumps(dict(install=[dict(download_info=info)])))
    with pytest.raises(ValueError, match="offline lock"):
        smoke.installation(tmp_path)
    report.write_text('{"install":[]}')
    with pytest.raises(ValueError, match="offline lock"):
        smoke.installation(tmp_path)


def _train(rank, uri, directory, cfg, resume):
    from test_grpo_smoke import TinyTokenizer, tiny

    class Tokenizer(TinyTokenizer):
        def pad(self, inputs, **kwargs):
            ids = torch.tensor(inputs["input_ids"])
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

    def load(*args):
        actor, ref, _, _ = tiny()
        return actor, ref, Tokenizer()

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        rows = tiny()[2]
        val = [dict(r, id="v" + r["id"], split="val") for r in rows[:4]]
        with patch.object(pilot, "_load", side_effect=load), patch.object(pilot, "_data", return_value=(rows, val)):
            pilot._worker(cfg, directory, torch.device("cpu"), resume=resume,
                          stop_after=None if resume else smoke.PAUSE)
    finally:
        dist.destroy_process_group()


def test_reproduce_smoke(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "unit"))
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from test_grpo_smoke import tiny

    _, cfg = smoke.smoke_config(tmp_path)
    assert cfg["train"]["seed"] == 42 and cfg["train"]["rounds"] == 30
    assert cfg["data"]["val_size"] == 4 and cfg["sampler"]["name"] == "s3"
    assert smoke.digest(smoke.LOCK) == smoke.LOCK_SHA
    cfg["generation"]["max_new_tokens"] = cfg["eval_generation"]["max_new_tokens"] = 4
    directory = tmp_path / "runs"

    def launch(label, resume=None):
        index = tmp_path / label
        uri = "file:///" + index.as_posix() if os.name == "nt" else index.as_uri()
        mp.spawn(_train, args=(uri, directory, cfg, resume), nprocs=2, join=True)

    launch("start")
    root, = directory.iterdir()
    assert root.name.startswith("countdown-pilot-s3-")
    paused = smoke.boundary(root / "s3")
    launch("resume", root.name)
    val = [dict(r, id="v" + r["id"], split="val") for r in tiny()[2][:4]]
    config = dict(cfg, world_size=2, backend="gloo")
    result = smoke.verify(root, config, paused, val)
    assert result["restored_step"] == 50 and result["steps"] == 60 and result["groups"] == 60
    assert result["validation"]["after"]["questions"] == 4
    with pytest.raises(ValueError, match="cursor"):
        smoke.verify(root, config, dict(paused, global_step=48), val)
    path = root / "s3/rank-0/after.json"
    predictions = json.loads(path.read_bytes())
    predictions[0]["id"] = "wrong"
    path.write_text(json.dumps(predictions))
    with pytest.raises(RuntimeError, match="validation IDs"):
        smoke.verify(root, config, paused, val)
