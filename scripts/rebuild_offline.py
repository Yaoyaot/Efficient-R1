"""Rebuild the stage 0 wheel selection in a new venv and repeat the GPU smoke test."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import url2pathname
import venv


ROOT = Path(__file__).resolve().parents[1]


def latest_audit(artifacts: Path) -> Path:
    complete = [p for p in artifacts.glob("offline-check.*/wheel-hashes.json")
                if p.with_name("resolution.json").is_file()]
    if not complete:
        raise ValueError("No completed wheel audit. Run bash scripts/check_offline_wheels.sh first.")
    return max(complete, key=lambda p: p.stat().st_mtime_ns).parent


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read_selection(audit: Path, requirements: Path) -> tuple[str, list[Path]]:
    report = json.loads((audit / "resolution.json").read_text(encoding="utf-8"))
    hashes = json.loads((audit / "wheel-hashes.json").read_text(encoding="utf-8"))
    pins = {}
    directories = set()
    for item in report["install"]:
        source = urlsplit(item["download_info"]["url"])
        if source.scheme != "file" or source.netloc not in ("", "localhost"):
            raise ValueError("The offline report must contain only local wheels")
        wheel = Path(url2pathname(source.path))
        if not wheel.is_absolute() or wheel.suffix != ".whl" or not wheel.is_file():
            raise ValueError(f"Missing or invalid local wheel: {wheel}")
        digest = hashes.pop(str(wheel), None)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Missing or invalid audit hash: {wheel.name}")
        name = canonical(item["metadata"]["name"])
        version = item["metadata"]["version"]
        if name in pins or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
            raise ValueError(f"Duplicate or invalid package: {name}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.!+_-]*", version):
            raise ValueError(f"Invalid package version: {name}")
        pins[name] = (version, digest)
        directories.add(wheel.parent)
    if hashes or not pins:
        raise ValueError("The audit hash inventory and selected wheels differ")
    for line in requirements.read_text(encoding="utf-8").splitlines():
        pin = line.partition("#")[0].strip()
        if not pin:
            continue
        name, _, version = pin.partition("==")
        if canonical(name) not in pins or pins[canonical(name)][0] != version:
            raise ValueError(f"Audit does not match requirements.in: {pin}. Repeat the wheel check.")
    lock = "".join(f"{name}=={version} --hash=sha256:{digest}\n"
                   for name, (version, digest) in sorted(pins.items()))
    return lock, sorted(directories)


def run_logged(command: list, log: Path, *, show: bool = False) -> None:
    print(f"step={log.stem}", flush=True)
    with log.open("wb") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if show or result.returncode:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        print("\n".join(lines[-25:]), flush=True)
    if result.returncode:
        raise RuntimeError(f"{log.stem} exited {result.returncode}. See {log}")


def install_locked(run: Path, lock: Path, directories: list[Path]) -> Path:
    target = run / "venv"
    # Use the source pip as installer so the new site-packages starts empty.
    venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(target)
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    pip = [sys.executable, "-I", "-B", "-m", "pip", "--python", str(python),
           "--isolated", "--disable-pip-version-check", "--no-cache-dir"]
    links = []
    for directory in directories:
        links.extend(["--find-links", directory.as_uri()])
    # All transitive dependencies are explicit. pip check validates their declared constraints.
    run_logged([*pip, "install", "--no-index", "--no-deps", "--only-binary=:all:",
                "--require-hashes", *links, "-r", lock, "--report", run / "installed.json"],
               run / "install.log")
    run_logged([*pip, "check"], run / "pip-check.log", show=True)
    run_logged([*pip, "freeze", "--all"], run / "pip-freeze.txt")
    return python


def publish_lock(candidate: Path, destination: Path) -> None:
    # Publish without linking the project lock to mutable files in the run directory.
    staging = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
    staged_path = Path(staging.name)
    try:
        with staging:
            staging.write(candidate.read_bytes())
        os.link(staged_path, destination)
    except FileExistsError:
        if destination.read_text(encoding="utf-8") != candidate.read_text(encoding="utf-8"):
            raise ValueError(f"Existing lock differs. Compare {destination} and {candidate}")
    finally:
        staged_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, help="completed artifacts/offline-check.* directory")
    args = parser.parse_args()
    os.umask(0o077)
    for key in ("PYTHONPATH", "PYTHONHOME"):
        os.environ.pop(key, None)
    os.environ.update(PIP_CONFIG_FILE=os.devnull, PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled")
    artifacts = ROOT / "artifacts"
    audit = args.audit.resolve() if args.audit else latest_audit(artifacts)
    print(f"audit={audit}", flush=True)
    lock, directories = read_selection(audit, ROOT / "requirements.in")
    destination = ROOT / "requirements.lock.txt"
    if destination.exists() and destination.read_text(encoding="utf-8") != lock:
        raise ValueError("Project lock differs from the selected audit. Check --audit before rebuilding.")

    artifacts.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=artifacts, prefix="offline-rebuild."))
    print(f"rebuild_dir={run}\nselected_wheels={len(lock.splitlines())}", flush=True)
    candidate = run / "candidate.txt"
    candidate.write_bytes(lock.encode("utf-8"))
    shutil.copyfile(ROOT / "requirements.in", run / "requirements.in")
    (run / "audit.txt").write_text(str(audit) + "\n", encoding="utf-8")
    run_logged([sys.executable, "-VV"], run / "python.txt")
    run_logged([sys.executable, "-I", "-B", "-m", "pip", "--version"], run / "source-pip.txt")
    if os.environ.get("CONDA_PREFIX"):
        conda = os.environ.get("CONDA_EXE") or "conda"
        run_logged([conda, "list", "--prefix", sys.prefix], run / "source-conda.txt")
    python = install_locked(run, candidate, directories)
    run_logged([python, "-I", "-B", "-c",
                "import torch, transformers, accelerate, datasets, peft\n"
                "from peft import LoraConfig, get_peft_model\n"
                "from torch.utils.tensorboard import SummaryWriter\n"
                "print('torch', torch.__version__, 'CUDA build', torch.version.cuda)"],
               run / "imports.log", show=True)
    run_logged([python, "-I", "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-s",
                "tests/integration/test_local_assets.py"], run / "smoke.log", show=True)
    publish_lock(candidate, destination)
    print(f"lock={destination}\nlock_sha256={hashlib.sha256(destination.read_bytes()).hexdigest()}")
    print("offline_rebuild=PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"{error}\noffline_rebuild=FAILED")
