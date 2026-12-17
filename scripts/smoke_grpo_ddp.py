"""Launch two then four local workers and keep both torchrun exit codes with the reports."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def launch(size: int, directory: Path, *, tag: str | None = None,
           config: str = "configs/grpo_ddp.yaml", extra: tuple[str, ...] = ()) -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    cmd = [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
           f"--nproc-per-node={size}", "-m", "efficient_r1.cli", "train",
           "--config", config, *extra]
    print(f"launching world_size={size}", flush=True)
    log = directory / (f"{tag}.log" if tag else f"world-{size}.log")
    summary = None
    paused = None
    with log.open("x", encoding="utf-8") as out, subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace"
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            out.write(line)
            out.flush()
            if line.startswith("summary="):
                summary = ROOT / line.strip().removeprefix("summary=")
            if line.startswith("paused_run="):
                paused = line.strip().removeprefix("paused_run=")
    result = {"world_size": size, "torchrun_exit": process.returncode, "log": log.name}
    if process.returncode == 0 and summary is not None and summary.is_file():
        result["summary"] = json.loads(summary.read_bytes())
    if process.returncode == 0 and paused:
        result["paused_run"] = paused
    return result


def main() -> None:
    import torch

    if torch.cuda.device_count() < 4 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Run once in an allocation with four visible GPUs. For two, use torchrun directly.")
    parent = ROOT / "artifacts" / "grpo-ddp"
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="check-", dir=parent))
    report = directory / "report.json"
    print(f"report_dir={directory}", flush=True)
    runs = []
    for size in (2, 4):
        result = launch(size, directory)
        runs.append(result)
        summary = result.get("summary", {})
        ok = (result["torchrun_exit"] == 0 and summary.get("status") == "PASS"
              and summary.get("world_size") == size and summary.get("backend") == "nccl")
        status = ("PASS" if size == 4 else "RUNNING") if ok else "INCOMPLETE"
        tmp = report.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(status=status, runs=runs), allow_nan=False, indent=2) + "\n",
                       encoding="utf-8")
        tmp.replace(report)
        if not ok:
            raise SystemExit(f"Stopped after world_size={size}. See {report} and {result['log']}")
    print(f"report={report}\ngrpo_ddp_suite=PASS")


if __name__ == "__main__":
    main()
