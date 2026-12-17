"""Shared read contract for local Countdown and GSM8K datasets."""

import hashlib
import json
from pathlib import Path


def validate_record(row: dict) -> None:
    """Check common fields and task-specific provenance without changing the row."""
    required = ("id", "task", "split", "prompt", "answer", "difficulty_bin", "source_revision")
    if not isinstance(row, dict) or not all(
        isinstance(row.get(key), str) and row[key].strip() for key in required
    ):
        raise ValueError("Missing or empty dataset text field")
    if "solution" in row and not isinstance(row["solution"], str):
        raise ValueError("Expected a text solution")
    meta = row.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError("Expected metadata mapping")
    if row["split"] not in ("train", "val", "test", "ood"):
        raise ValueError("Unknown dataset split")
    if row["task"] == "countdown":
        numbers = row.get("numbers")
        if (not isinstance(numbers, list) or len(numbers) not in (3, 4)
                or any(type(n) is not int or n <= 0 for n in numbers)):
            raise ValueError("Invalid Countdown numbers")
        if type(row.get("target")) is not int or row["answer"] != str(row["target"]):
            raise ValueError("Countdown answer and target disagree")
    elif row["task"] == "gsm8k":
        source = "test" if row["split"] == "test" else "train"
        if row["split"] == "ood" or meta.get("source_split") != source:
            raise ValueError("GSM8K source split mismatch")
        if type(meta.get("source_row")) is not int or meta["source_row"] < 1:
            raise ValueError("Expected a positive source row")
        if meta.get("question_truncated") is not False:
            raise ValueError("Missing truncation record or truncated GSM8K question")
    else:
        raise ValueError("Unknown dataset task")


def rl_prompt(row: dict) -> dict[str, str]:
    """Project a labeled row onto the only two fields needed for sampling."""
    validate_record(row)
    return {"id": row["id"], "prompt": row["prompt"]}


def read_split(manifest_path: Path, split: str) -> list[dict]:
    """Verify one requested split against the manifest, without opening other splits."""
    manifest = json.loads(manifest_path.read_bytes())
    if split not in ("train", "val", "test", "ood") or split not in manifest["splits"]:
        raise ValueError(f"Unavailable split: {split}")
    entry = manifest["splits"][split]
    if entry["file"] != f"{split}.jsonl":
        raise ValueError("Unexpected split filename")
    content = (manifest_path.parent / entry["file"]).read_bytes()
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise ValueError(f"{split}: SHA256 mismatch")
    rows = []
    for index, line in enumerate(content.splitlines(), 1):
        try:
            row = json.loads(line)
            validate_record(row)
            if (row["split"] != split or row["task"] != manifest["task"]
                    or row["source_revision"] != manifest["source_revision"]):
                raise ValueError("Row does not match manifest")
        except ValueError as error:
            raise ValueError(f"{split} row {index}: {error}") from error
        rows.append(row)
    ids = [row["id"] for row in rows]
    if len(ids) != entry["count"] or len(set(ids)) != len(ids) or ids != entry["ids"]:
        raise ValueError(f"{split}: row count or ordered IDs mismatch")
    return rows
