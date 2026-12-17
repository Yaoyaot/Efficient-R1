"""Verify pinned local model and GSM8K files without importing ML libraries."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import yaml


ROOT = Path(__file__).resolve().parents[1]
MODEL_TEXT_FILES = {
    "LICENSE", "config.json", "generation_config.json", "merges.txt",
    "tokenizer.json", "tokenizer_config.json", "vocab.json",
}


def restore_text_lf(path: Path, expected: str) -> None:
    original = path.read_bytes()
    restored = original.replace(b"\r\n", b"\n")
    if restored == original or hashlib.sha256(restored).hexdigest() != expected:
        return

    # Preserve the original bytes. Replace the directory entry so that any
    # other paths linked to the original inode keep their original contents.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".bak",
                                     delete=False) as backup:
        backup.write(original)
    staging = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    staged_path = Path(staging.name)
    try:
        with staging:
            staging.write(restored)
        shutil.copymode(path, staged_path)
        staged_path.replace(path)
    finally:
        staged_path.unlink(missing_ok=True)
    print(f"restored_lf={path} backup={backup.name}")


def verify_files(asset: dict, directory: Path, *, repair_model_text: bool = False) -> dict:
    if not directory.is_dir():
        raise ValueError(f"missing directory: {directory} (check path in the asset config)")
    missing = [name for name in asset["files"] if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"missing in {directory}: {', '.join(missing)}")

    record = {key: asset[key] for key in ("id", "source", "revision", "license")}
    record["files"] = {}
    for name, expected in asset["files"].items():
        path = directory / name
        if repair_model_text and name in MODEL_TEXT_FILES:
            restore_text_lf(path, expected)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(f"{name}: SHA256 mismatch; expected {expected}, got {actual}")
        record["files"][name] = {"bytes": path.stat().st_size, "sha256": actual}
    return record


def verify_model(asset: dict, directory: Path, *, repair_model_text: bool = False) -> dict:
    required = MODEL_TEXT_FILES | {"model.safetensors"}
    if not required.issubset(asset["files"]):
        raise ValueError("model hash list is incomplete")
    record = verify_files(asset, directory, repair_model_text=repair_model_text)
    # Local adapters, alternate weights or a separate chat template can override
    # what from_pretrained loads, even when the pinned files are present.
    allowed = set(asset["files"]) | {"configuration.json"}
    for path in directory.iterdir():
        if path.name not in allowed and (
            path.suffix in {".bin", ".safetensors", ".json", ".jinja", ".py"}
            or path.name == "chat_templates"
        ):
            raise ValueError(f"unexpected model or tokenizer file: {path.name}; use a clean snapshot")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    tokenizer = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    template = tokenizer.get("chat_template")
    if config.get("model_type") != "qwen2" or not isinstance(template, str) or not template.strip():
        raise ValueError("expected qwen2 model_type and a nonempty tokenizer chat_template")
    record["chat_template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
    return record


def verify_gsm8k(asset: dict, directory: Path) -> dict:
    if set(asset["splits"]) != {"train", "test"} or not {"LICENSE", "train.jsonl", "test.jsonl"}.issubset(asset["files"]):
        raise ValueError("expected GSM8K train/test splits and hashes for both files and LICENSE")
    record = verify_files(asset, directory)
    record["split_rows"] = {}
    for split, expected in asset["splits"].items():
        count = 0
        with (directory / f"{split}.jsonl").open(encoding="utf-8") as stream:
            for count, line in enumerate(stream, 1):
                row = json.loads(line)
                if not isinstance(row, dict) or not all(
                    isinstance(row.get(key), str) and row[key].strip() for key in ("question", "answer")
                ):
                    raise ValueError(f"{split} row {count}: expected nonempty question and answer")
        if count != expected:
            raise ValueError(f"{split}: expected {expected} rows, got {count}")
        record["split_rows"][split] = count
    return record


def verify_assets(config: dict, root: Path, *, repair_model_text: bool = False) -> Path:
    expected_models = {"Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"}
    models = config["models"]
    if len(models) != 2 or {model["id"] for model in models} != expected_models:
        raise ValueError("expected both Qwen2.5 Instruct snapshots (0.5B and 1.5B)")
    records = []
    errors = []
    assets = [(config["gsm8k"], verify_gsm8k)]
    check_model = partial(verify_model, repair_model_text=repair_model_text)
    assets.extend((asset, check_model) for asset in models)
    for asset, verify in assets:
        try:
            records.append(verify(asset, root / Path(asset["path"]).expanduser()))
        except (OSError, ValueError) as error:
            errors.append(f"{asset['id']}: {error}")
    if errors:
        raise ValueError("\n".join(errors))

    manifests = root / "artifacts" / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="assets-", dir=manifests))
    manifest = run / "assets.json"
    staging = run / "assets.tmp"
    staging.write_text(json.dumps({"assets": records}, indent=2) + "\n", encoding="utf-8")
    staging.replace(manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", required=True, action="store_true", help="check local files")
    parser.add_argument("--restore-text-lf", action="store_true",
                        help="in private model copies, back up and restore CRLF text only if its LF hash matches")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/assets.yaml")
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        manifest = verify_assets(config, ROOT, repair_model_text=args.restore_text_lf)
    except (KeyError, OSError, ValueError, yaml.YAMLError) as error:
        print(error, file=sys.stderr)
        print("asset_verification=FAILED", file=sys.stderr)
        return 1
    print(f"manifest={manifest}")
    print("asset_verification=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
