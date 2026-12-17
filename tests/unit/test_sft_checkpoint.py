"""Single-device SFT resume tests. No pretrained weights or GPU required."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from efficient_r1.utils.sft_checkpoint import restore_checkpoint, save_checkpoint
from scripts.check_sft_resume import tiny_loop, trace


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")


@pytest.fixture
def saved(tmp_path):
    loop, base = tiny_loop()
    next(trace(loop))
    path = save_checkpoint(loop, tmp_path, base_sha256=base, best=True)
    return loop, base, path


def test_resume_before_tail_and_across_epoch(saved, tmp_path):
    source, base, path = saved
    expected = list(trace(source))
    fresh, _ = tiny_loop()
    assert restore_checkpoint(fresh, tmp_path, base_sha256=base) == path
    assert fresh.completed_steps == 1 and fresh.supervised_tokens == 56
    actual = list(trace(fresh))
    assert actual == expected
    assert [s["examples"] for s in actual] == [3, 16, 3]
    assert len(set(actual[1]["ids"] + actual[2]["ids"])) == 19
    assert fresh.supervised_tokens == source.supervised_tokens == 130
    for a, b in zip(fresh.model.parameters(), source.model.parameters(), strict=True):
        assert torch.equal(a, b)
    torch.testing.assert_close(fresh.optimizer.state_dict(), source.optimizer.state_dict(), rtol=0, atol=0)
    assert fresh.scheduler.state_dict() == source.scheduler.state_dict()


def test_last_and_best_are_distinct_and_finished_run_never_replays(saved, tmp_path):
    source, base, first = saved
    list(trace(source))
    final = save_checkpoint(source, tmp_path, base_sha256=base)
    fresh, _ = tiny_loop()
    assert restore_checkpoint(fresh, tmp_path, base_sha256=base) == final
    assert list(fresh.run()) == []
    best, _ = tiny_loop()
    assert restore_checkpoint(best, tmp_path, base_sha256=base, ref="best") == first
    assert best.completed_steps == 1
    with pytest.raises(FileExistsError):
        save_checkpoint(best, tmp_path, base_sha256=base)


@pytest.mark.parametrize("filename", ["adapter_model.safetensors", "adapter_config.json", "training.pt"])
def test_corrupt_file_rejected_before_state_changes(saved, tmp_path, filename):
    _, base, path = saved
    with (path / filename).open("ab") as f:
        f.write(b"corrupt")
    fresh, _ = tiny_loop()
    weights = [p.detach().clone() for p in fresh.params]
    with pytest.raises(ValueError, match="SHA256"):
        restore_checkpoint(fresh, tmp_path, base_sha256=base)
    assert all(torch.equal(a, b) for a, b in zip(weights, fresh.params))
    assert fresh.completed_steps == 0 and not fresh.optimizer.state


@pytest.mark.parametrize("change", ["base", "order", "tokens", "seed", "lr", "cursor"])
def test_incompatible_resume(saved, tmp_path, change):
    _, base, path = saved
    fresh, _ = tiny_loop()
    if change == "base":
        base = "0" * 64
    elif change == "order":
        fresh.examples.reverse()
    elif change == "tokens":
        fresh.examples[0] = replace(fresh.examples[0], input_ids=(2, 4, 23, 24, 1))
    elif change == "seed":
        fresh.settings["seed"] += 1
    elif change == "lr":
        fresh.settings["learning_rate"] *= 2
    else:
        file = path / "manifest.json"
        manifest = json.loads(file.read_bytes())
        manifest["cursor"]["step"] += 1
        file.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="identity|cursor"):
        restore_checkpoint(fresh, tmp_path, base_sha256=base)


def test_save_failure_keeps_last_checkpoint(saved, tmp_path, monkeypatch):
    loop, base, first = saved
    next(trace(loop))

    def fail(*args, **kwargs):
        raise OSError("simulated disk failure")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail)
        with pytest.raises(OSError, match="disk failure"):
            save_checkpoint(loop, tmp_path, base_sha256=base)
    assert list(tmp_path.glob("step-*")) == [first]
    fresh, _ = tiny_loop()
    assert restore_checkpoint(fresh, tmp_path, base_sha256=base) == first


def test_do_not_save_unfinished_update(saved, tmp_path):
    loop, base, _ = saved
    handle = loop.params[0].register_hook(lambda g: g * float("nan"))
    with pytest.raises(RuntimeError, match="finite"):
        next(loop.run())
    handle.remove()
    assert not loop.at_update_boundary
    with pytest.raises(ValueError, match="completed optimizer"):
        save_checkpoint(loop, tmp_path, base_sha256=base)
    with pytest.raises(ValueError, match="fresh"):
        restore_checkpoint(loop, tmp_path, base_sha256=base)


def test_unsafe_ref_not_followed(saved, tmp_path):
    _, base, _ = saved
    (tmp_path / "refs.json").write_text('{"last": "../outside"}', encoding="utf-8")
    fresh, _ = tiny_loop()
    with pytest.raises(ValueError, match="invalid checkpoint reference"):
        restore_checkpoint(fresh, tmp_path, base_sha256=base)
