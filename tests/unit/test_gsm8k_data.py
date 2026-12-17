"""GSM8K import and shared dataset contracts with local synthetic fixtures."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from efficient_r1.data.countdown import build_countdown
from efficient_r1.data.gsm8k import build_gsm8k, normalize_number, parse_reference
from efficient_r1.data.schema import read_split, rl_prompt, validate_record
from efficient_r1.utils.config import read_yaml_mapping


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("text,expected", [
    (" 1,234 ", "1234"), ("+0.125", "1/8"), ("-12,345.50", "-24691/2"),
    ("-6/8", "-3/4"), ("-0.00", "0"), ("9,007,199,254,740,993", "9007199254740993"),
])
def test_exact_normalization(text, expected):
    assert normalize_number(text) == expected
    assert parse_reference(f"Other numbers 1 and 2.\r\n#### {text}\n") == ("Other numbers 1 and 2.", expected)


@pytest.mark.parametrize("answer", [
    "the answer is 2", "#### ", "#### 1\n#### 2", "inline #### 3", "#### 3\n4",
    "#### 1,23", "#### 1,2,345", "#### 1 or 2", "#### 1/0", "#### NaN",
    "#### 3.14 dollars", "#### 2%", "#### ≈3", "#### 1e4", "#### " + "1" * 129,
])
def test_ambiguous_or_malformed_references_fail(answer):
    with pytest.raises(ValueError):
        parse_reference(answer)


def put_file(asset, name, content):
    (Path(asset["path"]) / name).write_bytes(content)
    asset["files"][name] = hashlib.sha256(content).hexdigest()


def put_split(asset, split, questions):
    data = b"".join(
        (json.dumps({"question": q, "answer": "Private derivation 3 * 400.\n#### 1,200"}) + "\n").encode()
        for q in questions
    )
    put_file(asset, f"{split}.jsonl", data)
    asset["splits"][split] = len(questions)


@pytest.fixture
def source(tmp_path):
    raw = tmp_path / "original"
    raw.mkdir()
    asset = yaml.safe_load((ROOT / "configs/assets.yaml").read_bytes())["gsm8k"]
    asset["path"] = str(raw)
    put_file(asset, "LICENSE", b"MIT License")
    put_split(asset, "train", ["Long " * 1000] + [f"Question {i}?" for i in range(20)])
    put_split(asset, "test", ["Unseen A?", "Unseen B?"])
    config = read_yaml_mapping(ROOT / "configs/gsm8k.yaml")
    config.update(validation_size=5, pilot_train_size=8)
    return asset, config


def test_import_provenance_complete_questions_and_prompt_isolation(source, tmp_path):
    asset, config = source
    root = tmp_path / "built"
    manifest = build_gsm8k(asset, config, root)
    assert manifest["source_revision"] == asset["revision"]
    assert manifest["questions_truncated"] == 0 and not manifest["tokenizer_applied"]
    assert manifest["source"]["files"] == asset["files"]
    train, val, test = [read_split(root / "manifest.json", name) for name in ("train", "val", "test")]
    assert (len(train), len(val), len(test)) == (16, 5, 2)
    assert sorted(row["metadata"]["source_row"] for row in train + val) == list(range(1, 22))
    assert all(row["metadata"]["source_split"] == "train" for row in train + val)
    assert [row["metadata"]["source_row"] for row in test] == [1, 2]
    assert all(row["metadata"]["source_split"] == "test" for row in test)
    long = next(row for row in train + val if row["metadata"]["source_row"] == 1)
    assert long["prompt"].startswith("Long " * 1000)
    assert long["metadata"]["question_chars"] == 5000
    assert long["solution"] == "Private derivation 3 * 400." and long["answer"] == "1200"
    for name, expected in [("rl_prompts", train), ("pilot", train[:8])]:
        entry = manifest[name]
        content = (root / entry["file"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == entry["sha256"]
        prompt_rows = [json.loads(line) for line in content.splitlines()]
        assert prompt_rows == [{"id": r["id"], "prompt": r["prompt"]} for r in expected]
        assert b"Private" not in content and b"1200" not in content and b"####" not in content
    assert manifest["pilot"]["ids"] == [row["id"] for row in train[:8]]


def test_rebuild_and_split_do_not_depend_on_test(source, tmp_path):
    asset, config = source
    first = tmp_path / "first"
    built = build_gsm8k(asset, config, first)
    assert build_gsm8k(asset, config, first) == built
    second = build_gsm8k(asset, {**config, "seed": 77}, tmp_path / "second")
    assert built["splits"]["val"]["ids"] != second["splits"]["val"]["ids"]
    assert built["splits"]["test"] == second["splits"]["test"]
    put_split(asset, "test", ["Replace test only"])
    changed = build_gsm8k(asset, config, tmp_path / "changed")
    for name in ("train", "val"):
        assert changed["splits"][name] == built["splits"][name]


@pytest.mark.parametrize("field", ["revision", "license", "train_hash", "license_hash", "rows"])
def test_reject_source_mismatch_before_publication(source, tmp_path, field):
    asset, config = source
    if field in ("revision", "license"):
        asset[field] = "unexpected"
    elif field == "rows":
        asset["splits"]["test"] += 1
    else:
        name = "LICENSE" if field == "license_hash" else "train.jsonl"
        (Path(asset["path"]) / name).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="mismatch|expected"):
        build_gsm8k(asset, config, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_duplicates_and_invalid_labels_include_source_row(source, tmp_path):
    asset, config = source
    put_split(asset, "test", ["  QUESTION   0? "])
    with pytest.raises(ValueError, match="test row 1: Duplicate question with train row 2"):
        build_gsm8k(asset, config, tmp_path / "bad")
    put_file(asset, "test.jsonl", b'{"question":"other", "answer":"reason 5"}\n')
    with pytest.raises(ValueError, match="test row 1: Expected exactly one"):
        build_gsm8k(asset, config, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_shared_reader_rejects_corruption_and_keeps_original(source, tmp_path):
    root = tmp_path / "built"
    manifest = build_gsm8k(*source, root)
    path = root / "manifest.json"
    train = read_split(path, "train")
    with pytest.raises(ValueError, match="source split"):
        validate_record({**train[0], "split": "test"})
    with pytest.raises(ValueError, match="truncation"):
        validate_record({**train[0], "metadata": {**train[0]["metadata"], "question_truncated": True}})
    (root / "test.jsonl").write_bytes(b"changed")
    assert read_split(path, "train") == train
    with pytest.raises(ValueError, match="SHA256"):
        read_split(path, "test")
    with pytest.raises(ValueError, match="differs"):
        build_gsm8k(*source, root)
    assert (root / "test.jsonl").read_bytes() == b"changed"
    manifest["splits"]["train"]["ids"].reverse()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="ordered IDs"):
        read_split(path, "train")


def test_shared_reader_accepts_existing_countdown_format(tmp_path):
    config = read_yaml_mapping(ROOT / "configs/countdown.yaml")
    config["profiles"]["pilot"] = dict(train=6, val=3, test=2, ood=2)
    root = tmp_path / "countdown"
    build_countdown(config, "pilot", root)
    for split in ("train", "val", "test", "ood"):
        rows = read_split(root / "manifest.json", split)
        assert len(rows) == config["profiles"]["pilot"][split]
        assert rl_prompt(rows[0]) == {"id": rows[0]["id"], "prompt": rows[0]["prompt"]}
        with pytest.raises(ValueError, match="target"):
            validate_record({**rows[0], "answer": "wrong"})


def test_cli_local_assets_only(source, tmp_path):
    asset, config = source
    (tmp_path / "assets.yaml").write_text(yaml.safe_dump({"gsm8k": asset}), encoding="utf-8")
    (tmp_path / "split.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "efficient_r1.cli", "build-gsm8k",
         "--assets", "assets.yaml", "--config", "split.yaml"],
        cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES=""),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "gsm8k_build=PASS" in result.stdout
    assert (tmp_path / "data/gsm8k-v1/manifest.json").is_file()
