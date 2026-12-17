"""Compare real two-process Gloo DDP with an unsliced, single-process GRPO objective."""

import copy
from datetime import timedelta
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from efficient_r1.algorithms.grpo import grpo_loss, group_advantage
from efficient_r1.distributed.schedule import rank_rows
from efficient_r1.rollout.buffer import Rollout
from efficient_r1.rollout.generate import Samples
from efficient_r1.rollout.logprobs import score_actions
from efficient_r1.trainers.grpo import update


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(9, 9)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.table(input_ids))


def _parity(rank, reduction, zero_first):
    torch.manual_seed(42)
    policy = DDP(TinyPolicy(), broadcast_buffers=False).eval()
    full = copy.deepcopy(policy.module)
    ids = torch.tensor([[1, 0, 0, 0, 0], [1, 3, 0, 0, 0], [1, 4, 0, 0, 0], [1, 0, 0, 0, 0],
                        [2, 7, 3, 0, 0], [2, 6, 1, 4, 0], [2, 5, 4, 3, 0], [2, 8, 0, 0, 0]])
    lengths = torch.tensor([1, 2, 2, 1, 3, 4, 4, 2])
    mask = torch.arange(4)[None] < lengths[:, None]  # 6 vs 13 actions, EOS and padding share ID 0
    attention = torch.cat([torch.ones(8, 1, dtype=torch.bool), mask], 1)
    rewards = [[0, 0, 0, 0] if zero_first else [0, 1, 1, 0], [1, 0, 0, 0]]
    adv = group_advantage(torch.tensor(rewards)).flatten()
    new = score_actions(full, ids, attention, mask, .8)
    old = new.detach().clone()
    target = grpo_loss(new, old, old, adv, mask, reduction=reduction)
    target.mean().backward()
    expected_norm = nn.utils.clip_grad_norm_(full.parameters(), 100.)
    torch.optim.SGD(full.parameters(), lr=.1).step()

    rows = slice(4 * rank, 4 * rank + 4)
    batch = Samples((str(rank),), 4, 0, .8, ids[rows], attention[rows], mask[rows],
                    lengths[rows], ("eos",) * 4, old[rows], 0.)
    local = Rollout(batch, old[rows], old[rows])
    result = update(policy, torch.optim.SGD(policy.parameters(), lr=.1), local, adv[rows],
                    rollout_version=0, train={"microbatch_size": 1, "max_grad_norm": 100.},
                    loss={"reduction": reduction})
    assert result["valid_tokens"] == [6, 13][rank] and result["global_valid_tokens"] == 19
    assert result["denominator"] == (8 if reduction == "sequence" else 19)
    assert result["loss"] == pytest.approx(target.mean().item(), abs=1e-6)
    assert result["grad_norm"] == pytest.approx(expected_norm.item(), abs=1e-6)
    assert result["grad_norm"] > 0 and result["adapter_delta_l2"] > 0
    actual = policy.module.table.weight
    expected = full.table.weight
    torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    return {"reduction": reduction, "zero_first": zero_first,
            "grad_max_error": (actual.grad - expected.grad).abs().max().item(),
            "param_max_error": (actual.detach() - expected.detach()).abs().max().item()}


def _worker(rank, uri, path, online=False):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        if online:
            _online(path)
            return
        cases = [_parity(rank, reduction, zero) for reduction in ("sequence", "token")
                 for zero in (False, True)]
        (path / f"errors-{rank}.json").write_text(json.dumps(cases), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def _spawn(tmp_path, online=False):
    rendezvous = tmp_path / "rendezvous"
    uri = "file:///" + rendezvous.as_posix() if os.name == "nt" else rendezvous.as_uri()
    mp.spawn(_worker, args=(uri, tmp_path, online), nprocs=2, join=True)


def test_two_workers_match_full_batch(tmp_path):
    _spawn(tmp_path)
    for rank in range(2):
        print(rank, (tmp_path / f"errors-{rank}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("world", [2, 4])
def test_rank_draw_is_disjoint_and_round_aligned(world):
    draw = [dict(id=str(i), split="train", task="countdown") for i in range(10 * world)]
    shards = [rank_rows(draw, rank, world, 10) for rank in range(world)]
    assert [item for group in zip(*shards) for item in group] == draw
    with pytest.raises(ValueError, match="complete"):
        rank_rows(draw[:-1], 0, world, 10)
    with pytest.raises(ValueError, match="distinct"):
        rank_rows(draw[:-1] + draw[:1], 0, world, 10)
    draw[-1]["split"] = "val"
    with pytest.raises(ValueError, match="training"):
        rank_rows(draw, 0, world, 10)


def _online(root):
    from test_grpo_smoke import TinyTokenizer, tiny
    from efficient_r1.trainers import ddp
    from efficient_r1.utils.config import load_config

    config = ddp.resolve(load_config(Path("configs/grpo_ddp.yaml")))
    config["generation"]["max_new_tokens"] = 4
    torch.manual_seed(42)
    policy, ref, rows, _ = tiny()
    draw = [dict(rows[0], id=str(i)) for i in range(20)]
    # Substitute only the offline assets. Use the real DDP worker, sampling and verifier.
    with patch.object(ddp, "_load", return_value=(policy, ref, TinyTokenizer())), (
            patch.object(ddp, "training_rows", return_value=draw)):
        ddp._worker(config, root, torch.device("cpu"))


def test_online_workers_agree_and_charge_all_tokens(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "unit"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    _spawn(tmp_path, online=True)
    report, = tmp_path.glob("*/summary.json")
    result = json.loads(report.read_bytes())
    assert result["status"] == "PASS" and result["adapter_match"]
    assert result["steps"] == 20 and result["changed_steps"] > 0
    assert result["groups"] == 20 and result["completions"] == 80
    assert result["ranks"][0]["prompt_ids"] == [str(i) for i in range(0, 20, 2)]
    assert result["ranks"][1]["prompt_ids"] == [str(i) for i in range(1, 20, 2)]
    tokens = sum(len(item["token_ids"]) for f in report.parent.glob("rank-*/samples.jsonl")
                 for line in f.read_bytes().splitlines() for item in json.loads(line)["completions"])
    assert result["budget_generated_tokens"] == tokens and result["train_tokens"] == tokens * 2
    logs = [json.loads(line) for line in (report.parent / "global_steps.jsonl").read_bytes().splitlines()]
    assert len(logs) == 20 and all(x["denominator"] == 8 for x in logs)
    assert sum(x["valid_tokens"] for x in logs) == 2 * tokens
    assert result["max_clip_fraction"] == max(x["clip_fraction"] for x in logs)
    assert result["sampling_old_abs_p99"] <= result["sampling_old_abs_max"]


@pytest.mark.parametrize("failed", [False, True])
def test_suite_requires_successful_worker_exit(tmp_path, monkeypatch, failed):
    from scripts import smoke_grpo_ddp as suite

    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    launched = []

    def fake_launch(size, directory):
        launched.append(size)
        return dict(world_size=size, torchrun_exit=int(failed), log="test.log",
                    summary=dict(status="PASS", world_size=size, backend="nccl"))

    monkeypatch.setattr(suite, "launch", fake_launch)
    if failed:
        with pytest.raises(SystemExit, match="Stopped"):
            suite.main()
    else:
        suite.main()
    assert launched == ([2] if failed else [2, 4])
    (report,) = tmp_path.glob("artifacts/grpo-ddp/*/report.json")
    assert json.loads(report.read_bytes())["status"] == ("INCOMPLETE" if failed else "PASS")
