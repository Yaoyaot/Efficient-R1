"""Build an offline, reproducible GSM8K split from pinned original JSONL files."""

from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import tempfile

from .schema import rl_prompt, validate_record


_INTEGER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_NUMBER = re.compile(rf"[+-]?{_INTEGER}(?:\.[0-9]+|/{_INTEGER})?")
_INSTRUCTION = (
    "\n\nEnd with exactly one line in the format Answer: <number>. "
    "Use an exact integer, decimal or fraction without units."
)


def normalize_number(text: str) -> str:
    """Return a reduced rational string for a single exact numeric literal."""
    text = text.strip()
    if len(text) > 128 or not _NUMBER.fullmatch(text):
        raise ValueError("Expected a single signed integer, decimal or fraction")
    clean = text.replace(",", "")
    if "/" in clean:
        numerator, denominator = clean.split("/")
        if int(denominator) == 0:
            raise ValueError("Zero denominator")
        value = Fraction(int(numerator), int(denominator))
    else:
        value = Fraction(Decimal(clean))
    return str(value)


def parse_reference(answer: str) -> tuple[str, str]:
    """Keep the derivation separate from the unique final line of a gold label."""
    if answer.count("####") != 1:
        raise ValueError("Expected exactly one #### marker")
    solution, _, last = answer.rstrip().rpartition("\n")
    if not last.startswith("####"):
        raise ValueError("Expected #### at the start of the final line")
    return solution.rstrip(), normalize_number(last[4:])


def _checked_file(asset: dict, name: str) -> bytes:
    content = (Path(asset["path"]).expanduser() / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != asset["files"][name]:
        raise ValueError(f"{name}: SHA256 mismatch")
    return content


def _read_source(asset: dict, split: str, seen: dict[str, str]) -> list[dict]:
    lines = _checked_file(asset, f"{split}.jsonl").splitlines()
    if len(lines) != asset["splits"][split]:
        raise ValueError(f"{split}: expected {asset['splits'][split]} rows, got {len(lines)}")
    rows = []
    for index, line in enumerate(lines, 1):
        location = f"{split} row {index}"
        try:
            raw = json.loads(line)
            if not isinstance(raw, dict) or not all(
                isinstance(raw.get(k), str) and raw[k].strip() for k in ("question", "answer")
            ):
                raise ValueError("Expected a nonempty question and answer")
            question = raw["question"]
            key = " ".join(question.casefold().split())
            if key in seen:
                raise ValueError(f"Duplicate question with {seen[key]}")
            seen[key] = location
            solution, answer = parse_reference(raw["answer"])
        except ValueError as error:
            raise ValueError(f"{location}: {error}") from error
        rows.append({
            "id": f"gsm8k-{split}-{index:05d}", "task": "gsm8k", "split": split,
            "prompt": question + _INSTRUCTION, "solution": solution, "answer": answer,
            "difficulty_bin": "unrated", "source_revision": asset["revision"],
            "metadata": {"source_split": split, "source_row": index,
                         "question_chars": len(question), "question_truncated": False},
        })
    return rows


def _json_line(row: dict) -> bytes:
    return (json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def build_gsm8k(asset: dict, config: dict, destination: Path) -> dict:
    """Validate raw sources and publish an immutable local dataset."""
    if (asset["id"] != "openai/grade-school-math" or asset["license"] != "MIT"
            or asset["source"] != "https://github.com/openai/grade-school-math"
            or asset["revision"] != config["revision"]
            or not re.fullmatch("[0-9a-f]{40}", config["revision"])):
        raise ValueError("GSM8K source, revision or license mismatch")
    seed, n_val, n_pilot = config["seed"], config["validation_size"], config["pilot_train_size"]
    if (type(seed) is not int or seed < 0 or type(n_val) is not int or n_val < 1
            or type(n_pilot) is not int or n_pilot < 1 or n_val + n_pilot > asset["splits"]["train"]):
        raise ValueError("Invalid seed, validation size or pilot size")
    license_bytes = _checked_file(asset, "LICENSE")
    seen = {}
    train = _read_source(asset, "train", seen)
    # Rank by source identity alone. Gold answers and test data have no role here.
    train.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode("ascii")).digest())
    val, train = train[:n_val], train[n_val:]
    for row in val:
        row["split"] = "val"
    test = _read_source(asset, "test", seen)

    manifest = {
        "task": "gsm8k", "source_revision": asset["revision"], "config": config,
        "source": {k: asset[k] for k in ("id", "source", "revision", "license", "files", "splits")},
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("gsm8k.py", "schema.py")
        },
        "tokenizer_applied": False, "questions_truncated": 0, "splits": {},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staging = Path(scratch) / "dataset"
        staging.mkdir()
        (staging / "LICENSE").write_bytes(license_bytes)

        def write_rows(name: str, rows: list[dict]) -> dict:
            content = b"".join(_json_line(row) for row in rows)
            (staging / name).write_bytes(content)
            return {"file": name, "count": len(rows), "sha256": hashlib.sha256(content).hexdigest()}

        for split, rows in (("train", train), ("val", val), ("test", test)):
            for row in rows:
                validate_record(row)
            manifest["splits"][split] = {
                **write_rows(f"{split}.jsonl", rows), "ids": [row["id"] for row in rows],
            }
        prompts = [rl_prompt(row) for row in train]
        manifest["rl_prompts"] = write_rows("train_prompts.jsonl", prompts)
        manifest["pilot"] = {
            **write_rows("pilot_train_prompts.jsonl", prompts[:n_pilot]),
            "ids": [row["id"] for row in prompts[:n_pilot]],
        }
        (staging / "manifest.json").write_bytes(_json_line(manifest))
        if destination.exists():
            for path in staging.iterdir():
                existing = destination / path.name
                if not existing.is_file() or existing.read_bytes() != path.read_bytes():
                    raise ValueError(f"Existing dataset differs at {existing}. Choose a new --output-dir")
        else:
            staging.rename(destination)
    return manifest
