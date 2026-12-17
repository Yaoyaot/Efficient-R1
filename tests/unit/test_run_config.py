import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from efficient_r1.utils.config import load_config, resolved_yaml
from efficient_r1.utils.logging import create_run, open_run
from efficient_r1.utils.rng import seed_everything


PROJECT = Path(__file__).resolve().parents[2]
EXAMPLE = PROJECT / "configs/random_walk.yaml"


def test_override_and_stable_config_hash(tmp_path):
    config = load_config(EXAMPLE, ["train.seed=123"])
    assert config["train"]["seed"] == 123
    assert load_config(EXAMPLE)["train"]["seed"] == 42
    path = tmp_path / "equivalent.yaml"
    path.write_text(yaml.safe_dump(dict(reversed(config.items())), sort_keys=False), encoding="utf-8")
    assert resolved_yaml(load_config(path)) == resolved_yaml(config)
    assert resolved_yaml(load_config(EXAMPLE)) != resolved_yaml(config)


@pytest.mark.parametrize("override", [
    "train.sead=42", "train.seed=true", "train.seed=-1", "train.seed=4294967296",
    "train.seed=", "train.seed", "algorithm.name=../escape", "train={seed: 1}",
])
def test_bad_override_fails_before_registration(override):
    with pytest.raises(ValueError):
        load_config(EXAMPLE, [override])


def test_duplicate_keys_and_nonfinite_values_are_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    for suffix in ("train: {seed: 123}", "lr: .nan", "x: &shared [1]\ny: *shared"):
        path.write_text(EXAMPLE.read_text(encoding="utf-8") + "\n" + suffix, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)


def test_cpu_random_sequences_restart():
    python_state = random.getstate()
    numpy_state = np.random.get_state()

    def draw(seed):
        seed_everything(seed)
        return random.random(), np.random.random(), torch.rand(3, device="cpu").tolist()

    try:
        with torch.random.fork_rng(devices=[]):
            first = draw(42)
            assert first == draw(42)
            assert first != draw(123)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def test_fresh_id_and_strict_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(EXAMPLE)
    first = create_run(tmp_path, config)
    second = create_run(tmp_path, config)
    assert first != second
    assert open_run(tmp_path, first.name) == config
    assert open_run(tmp_path, second.name) == config
    with pytest.raises(ValueError):
        open_run(tmp_path, "../somewhere")
    path = first / "resolved.yaml"
    path.write_bytes(path.read_bytes().replace(b"42", b"24"))
    with pytest.raises(ValueError, match="hash mismatch"):
        open_run(tmp_path, first.name)


def test_cli_saves_the_actual_config_and_reopens_it(tmp_path):
    lock = tmp_path / "requirements.lock.txt"
    lock.write_bytes(b"fixture==1.0\n")
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "src"), CUDA_VISIBLE_DEVICES="")

    def cli(*args):
        return subprocess.run([sys.executable, "-B", "-m", "efficient_r1.cli", "init-run", *args],
                              env=env, cwd=tmp_path, capture_output=True, text=True, timeout=90)

    result = cli("--config", str(EXAMPLE), "--set", "train.seed=123")
    assert result.returncode == 0, result.stderr
    directory, = (tmp_path / "artifacts/runs").iterdir()
    assert directory.name.startswith("random_walk-mc-uniform-s123-")
    content = (directory / "resolved.yaml").read_bytes()
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    assert record["run_id"] == directory.name
    assert record["config_hash"] == hashlib.sha256(content).hexdigest()
    assert record["seed"] == yaml.safe_load(content)["train"]["seed"] == 123
    assert record["lock_sha256"] == hashlib.sha256(lock.read_bytes()).hexdigest()
    assert (directory / lock.name).read_bytes() == lock.read_bytes()
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    reopened = cli("--resume", directory.name)
    assert reopened.returncode == 0, reopened.stderr
    assert f"run_id={directory.name}" in reopened.stdout
    assert cli("--resume", directory.name, "--set", "train.seed=42").returncode != 0
    lock.write_bytes(b"fixture==2.0\n")
    assert cli("--resume", directory.name).returncode != 0
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}
