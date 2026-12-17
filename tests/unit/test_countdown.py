"""Offline Countdown generation checks, independent of the model reward parser."""

import ast
from collections import Counter
from fractions import Fraction
import hashlib
import itertools
import json
import operator
import os
from pathlib import Path
import subprocess
import sys

import pytest

from efficient_r1.data.countdown import build_countdown, count_solutions, generate_countdown
from efficient_r1.data.split import countdown_id, countdown_split, number_group
from efficient_r1.utils.config import read_yaml_mapping


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/countdown.yaml"


def check_witness(row):
    """Only parse short, locally generated evidence. Never execute the label."""
    operators = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                 ast.Div: operator.truediv}
    leaves = []

    def visit(node, depth):
        assert depth <= 3
        if isinstance(node, ast.Constant):
            assert type(node.value) is int and node.value > 0
            leaves.append(node.value)
            return Fraction(node.value)
        assert isinstance(node, ast.BinOp) and type(node.op) in operators
        left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
        assert not isinstance(node.op, ast.Div) or right
        return operators[type(node.op)](left, right)

    assert len(row["solution"]) <= 128
    tree = ast.parse(row["solution"])
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr)
    assert visit(tree.body[0].value, 0) == row["target"]
    assert Counter(leaves) == Counter(row["numbers"])


def test_known_solutions_repetitions_and_fractional_intermediate():
    assert count_solutions([1, 1, 1], 3) == 2
    assert count_solutions([3, 3, 8, 8], 24) == 1
    assert count_solutions([1, 1, 1], 9) == 0
    check_witness({"numbers": [3, 3, 8, 8], "target": 24, "solution": "8/(3-8/3)"})


@pytest.mark.parametrize("numbers", [[2, 3, 4], [1, 2, 2, 4], [1, 3, 5, 7]])
def test_solution_count_against_forward_enumeration(numbers):
    # Enumerate leaf orders and binary tree shapes, without inverse lookups or caching.
    def results(order):
        if len(order) == 1:
            yield Fraction(order[0])
            return
        for i in range(1, len(order)):
            for a, b in itertools.product(results(order[:i]), results(order[i:])):
                yield from (a + b, a - b, a * b)
                if b:
                    yield a / b

    exact = Counter(v for order in set(itertools.permutations(numbers)) for v in results(order))
    for target in range(1, 31):
        assert count_solutions(numbers, target) == exact[target]


def test_group_identity_preserves_repetitions_but_ignores_order_and_target():
    a, b = [2, 2, 3, 4], [4, 3, 2, 2]
    assert number_group(a) == number_group(b) == (2, 2, 3, 4)
    assert number_group(a) != number_group([2, 3, 3, 4])
    assert countdown_split(a, 1729) == countdown_split(b, 1729)
    assert countdown_id(a, 11) == countdown_id(b, 11) != countdown_id(b, 12)


def check_splits(rows, config, profile):
    ids, keys, assignments = set(), set(), {}
    assert {s: len(items) for s, items in rows.items()} == config["profiles"][profile]
    for split, items in rows.items():
        lo, hi = config["ood_numbers" if split == "ood" else "numbers"]
        for row in items:
            numbers, target = row["numbers"], row["target"]
            assert len(numbers) in (3, 4) and all(lo <= n <= hi for n in numbers)
            assert config["targets"][0] <= target <= config["targets"][1]
            assert row["task"] == "countdown" and row["split"] == split
            assert row["answer"] == str(target)
            assert row["source_revision"] and row["difficulty_bin"]
            assert row["metadata"]["solution_count"] > 0
            assert row["solution"] not in row["prompt"] and "Answer:" in row["prompt"]
            group = tuple(sorted(numbers))
            assert assignments.setdefault(group, split) == split
            assert (group, target) not in keys and row["id"] not in ids
            keys.add((group, target))
            ids.add(row["id"])
            check_witness(row)
    return len(assignments)


def test_whole_pilot_has_valid_disjoint_evidence():
    config = read_yaml_mapping(CONFIG)
    rows = generate_countdown(config, "pilot")
    check_splits(rows, config, "pilot")


@pytest.fixture
def tiny():
    config = read_yaml_mapping(CONFIG)
    config["profiles"] = {
        "pilot": {"train": 12, "val": 3, "test": 5, "ood": 4},
        "main": {"train": 50, "val": 10, "test": 15, "ood": 4},
    }
    return config


def test_expansion_keeps_each_pilot_prefix_and_seed_controls_sample(tiny):
    pilot = generate_countdown(tiny, "pilot")
    main = generate_countdown(tiny, "main")
    for name, items in pilot.items():
        assert items == main[name][:len(items)]
    assert generate_countdown({**tiny, "seed": tiny["seed"] + 1}, "pilot") != pilot


def test_manifest_hashes_prompt_projection_and_immutable_rebuild(tmp_path, tiny):
    path = tmp_path / "first"
    manifest = build_countdown(tiny, "pilot", path)
    assert json.loads((path / "manifest.json").read_bytes()) == manifest
    assert build_countdown(tiny, "pilot", path) == manifest
    other = tmp_path / "second"
    build_countdown(tiny, "pilot", other)
    for file in path.iterdir():
        assert file.read_bytes() == (other / file.name).read_bytes()
    for entry in [*manifest["splits"].values(), manifest["rl_prompts"]]:
        content = (path / entry["file"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == entry["sha256"]
        records = [json.loads(line) for line in content.splitlines()]
        assert len(records) == entry["count"]
        if "ids" in entry:
            assert [row["id"] for row in records] == entry["ids"]
    train = [json.loads(line) for line in (path / "train.jsonl").read_bytes().splitlines()]
    prompts = [json.loads(line) for line in (path / "train_prompts.jsonl").read_bytes().splitlines()]
    assert prompts == [{"id": r["id"], "prompt": r["prompt"]} for r in train]
    (path / "train.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        build_countdown(tiny, "pilot", path)
    assert (path / "train.jsonl").read_bytes() == b"changed"


@pytest.mark.parametrize("change", [
    {"ood_numbers": [20, 30]}, {"numbers": [0, 10]}, {"seed": True}, {"targets": [20, 10]},
    {"profiles": {"pilot": {"train": 1, "test": 1, "val": 1, "ood": 0}}},
])
def test_reject_invalid_config(tiny, change):
    with pytest.raises(ValueError):
        generate_countdown({**tiny, **change}, "pilot")


def test_impossible_quotas_fail_without_partial_dataset(tiny, tmp_path):
    with pytest.raises(ValueError, match="Candidate limit"):
        build_countdown({**tiny, "numbers": [1, 1]}, "pilot", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_cli_offline_from_another_directory(tmp_path, tiny):
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps(tiny), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "efficient_r1.cli", "build-countdown", "--config", str(config)],
        cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES=""),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "countdown_build=PASS" in result.stdout
    assert (tmp_path / "data/countdown-v1/pilot/manifest.json").is_file()
