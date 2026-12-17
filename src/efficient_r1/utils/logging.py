"""Create immutable configuration records for local runs."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

from .config import load_config, read_yaml_mapping, resolved_yaml


def _git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parent)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _source_hash() -> str:
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def create_run(root: Path, config: dict) -> Path:
    content = resolved_yaml(config)
    commit = _git_commit()
    source_hash = _source_hash()
    revision = commit[:12] if commit else f"src{source_hash[:12]}"
    seed = config["train"]["seed"]
    run_id = "-".join([config["data"]["task"], config["algorithm"]["name"],
                       config["sampler"]["name"], f"s{seed}", revision, uuid.uuid4().hex[:12]])
    metadata = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "source_sha256": source_hash,
        "config_hash": hashlib.sha256(content).hexdigest(),
        "seed": seed,
    }
    lock = Path("requirements.lock.txt")
    root.mkdir(parents=True, exist_ok=True)
    destination = root / run_id
    # Publish the directory only when the complete record is ready.
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        staging = Path(scratch) / run_id
        staging.mkdir()
        if lock.is_file():
            locked = lock.read_bytes()
            metadata["lock_sha256"] = hashlib.sha256(locked).hexdigest()
            (staging / lock.name).write_bytes(locked)
        (staging / "resolved.yaml").write_bytes(content)
        (staging / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)
    return destination


def open_run(root: Path, run_id: str) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Expected a run ID, not a path")
    directory = root / run_id
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    path = directory / "resolved.yaml"
    if metadata["run_id"] != run_id or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["config_hash"]:
        raise ValueError("Run ID or saved configuration hash mismatch")
    config = load_config(path)
    if metadata["seed"] != config["train"]["seed"]:
        raise ValueError("Seed differs from the saved run")
    current_source = _source_hash()
    if metadata["source_sha256"] != current_source:
        # Only the released E4 scheduling update may resume the original E4 source.
        transition = Path(__file__).resolve().parents[3] / "configs/e4_session_compat.yaml"
        if (config.get("scope") != "countdown_main" or config["algorithm"]["name"] != "countdown_main"
                or not transition.is_file() or read_yaml_mapping(transition) != {
                    "original": metadata["source_sha256"], "updated": current_source}):
            raise ValueError("Source differs from the saved run")
    if "lock_sha256" in metadata:
        saved = (directory / "requirements.lock.txt").read_bytes()
        current = Path("requirements.lock.txt").read_bytes()
        if hashlib.sha256(saved).hexdigest() != metadata["lock_sha256"] or saved != current:
            raise ValueError("Dependency lock differs from the saved run")
    return config
