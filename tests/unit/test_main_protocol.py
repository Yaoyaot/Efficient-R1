"""Check the pre-registered matrix and replay its budgets with synthetic action counts."""

import hashlib
from pathlib import Path

import pytest

from efficient_r1.sampling.bds import BDSSampler
from efficient_r1.sampling.budget import GroupReport, GroupUsage
from efficient_r1.sampling.difficulty import DifficultySampler
from efficient_r1.sampling.post_filter import Draw, PostFilterSampler
from efficient_r1.sampling.uniform import UniformSampler
from efficient_r1.utils.config import read_yaml_mapping


PROTOCOL = Path("configs/main_protocol.yaml")
PLAN = read_yaml_mapping(PROTOCOL)


def _sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_frozen_matrix_and_inputs():
    assert _sha(PROTOCOL) == "ac189125c4918103e94b6b31ac04c2bd037f9f61cc25f30c12a3beba30be18cc"
    for pin in PLAN["pins"].values():
        assert _sha(Path(pin["path"])) == pin["sha256"], pin["path"]
    runs = [(task, method, seed) for task, cfg in PLAN["tasks"].items()
            for method in cfg["methods"] for seed in PLAN["seeds"]]
    assert len(set(runs)) == len(runs) == 12
    assert sum(PLAN["tasks"][task]["budget"] for task, _, _ in runs) == 2_400_000
    for cfg in PLAN["tasks"].values():
        assert cfg["interim_tokens"] == [cfg["budget"] // 2]


@pytest.mark.parametrize("task,method", [(task, method) for task, cfg in PLAN["tasks"].items()
                                         for method in cfg["methods"]])
def test_budget_boundaries_with_four_synthetic_groups(tmp_path, task, method):
    cfg = PLAN["tasks"][task]
    gen = PLAN["generation"]
    settings = {k: read_yaml_mapping(Path(PLAN["pins"][k]["path"]))
                for k in ("difficulty", "bds", "post_filter")}
    classes = dict(s0=UniformSampler, s1=PostFilterSampler, s2=DifficultySampler, s3=BDSSampler)
    extra = dict(s0={}, s1=settings["post_filter"], s2=settings["difficulty"],
                 s3={**settings["difficulty"], **settings["bds"]})
    rows = [dict(id=str(i), task=task, split="train", difficulty_bin="fixture")
            for i in range(cfg["train_size"])]
    sampler = classes[method](rows, tmp_path / "ledger.jsonl", seed=PLAN["seeds"][0],
                              world_size=PLAN["world_size"], limit=cfg["budget"],
                              group_size=gen["group_size"], max_new_tokens=gen["max_new_tokens"],
                              policy_epochs=PLAN["train"]["policy_epochs"], **extra[method])
    length = 13 if task == "countdown" else 125
    generated = accepted = steps = 0
    while (draw := sampler.choose()) is not None:
        while True:
            ticket = draw.ticket if isinstance(draw, Draw) else draw
            assert ticket.policy_version == steps
            # S1: first round exhausts retries. Each later round needs one refill.
            mixed = method != "s1" or (ticket.round_id > 1 and ticket.attempt == 2)
            usage = [GroupUsage(key, steps, (length,) * 4, ("eos",) * 4) for key in ticket.prompt_ids]
            generated += sum(sum(u.lengths) for u in usage)
            reports = [GroupReport(u, (mixed, False, False, False)) for u in usage]
            if method == "s1":
                draw = sampler.charge(draw, reports)
                if isinstance(draw, Draw):
                    continue
                assert draw.skipped == (ticket.round_id == 1)
            else:
                sampler.charge(draw, usage if method == "s0" else reports)
            break
        if mixed:
            accepted += 16 * length
            steps += 2
        row = sampler.update(policy_steps=2 if mixed else 0)
        assert (row["budget_generated_tokens"], row["accepted_tokens"]) == (generated, accepted)
        assert (row["policy_step"], row["train_tokens"]) == (steps, accepted * 2)
    assert generated == (143_936 if task == "countdown" else 294_000)
    assert 0 <= cfg["budget"] - generated < 6144
    assert accepted == (344 * 208 if method == "s1" else generated)
