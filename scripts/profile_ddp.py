"""Run E6 in isolated local processes. No model download, test split or saved policy."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

CASES = {"scale-1": 1, "scale-2": 2, "scale-4": 4, "lora-plain": 1,
         "lora-gc": 1, "full-plain": 1, "full-gc": 1}
RUNS = ROOT / "artifacts" / "runs"


def _worker(run_id, case):
    import torch
    import torch.distributed as dist

    from efficient_r1.trainers.profile import worker
    from efficient_r1.utils.logging import open_run

    cfg = open_run(RUNS, run_id)
    size = CASES[case]
    if size != int(os.environ.get("WORLD_SIZE", "1")) or int(os.environ.get("LOCAL_WORLD_SIZE", "1")) != size:
        raise ValueError("Expected local workers matching the requested case")
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if not torch.cuda.is_bf16_supported():
        raise ValueError(f"BF16 unavailable on {device}")
    if size > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=5), device_id=device)
    try:
        worker(cfg, RUNS / run_id, case, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _launch(root, case, size):
    cmd = [sys.executable, "-B"]
    if size > 1:
        cmd.extend(["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={size}"])
    cmd.extend([str(Path(__file__).resolve()), "--worker", root.name, "--case", case])
    path = root / case
    path.mkdir()
    print(f"starting={case} world_size={size}", flush=True)
    with (path / "launch.log").open("x", encoding="utf-8") as log, subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
    return proc.returncode


def run(config: Path) -> None:
    import torch
    import transformers
    import peft

    from efficient_r1.trainers.online_loop import _write
    from efficient_r1.trainers.profile import resolve
    from efficient_r1.trainers.profile_report import compare, summarize
    from efficient_r1.utils.config import load_config
    from efficient_r1.utils.logging import create_run

    if (int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() < 4
            or not torch.distributed.is_nccl_available()):
        raise SystemExit("Run once with four allocated GPUs and NCCL. Do not wrap the launcher in torchrun.")
    cfg = resolve(load_config(config))
    root = create_run(RUNS, cfg)
    output = root / "report.json"
    print(f"run_dir={root}", flush=True)
    report = dict(json.loads((root / "run.json").read_bytes()), status="RUNNING", scope="E6",
                  torch=str(torch.__version__), cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                  peft=peft.__version__, transformers=transformers.__version__,
                  launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  train_sha256=cfg["train_sha256"], model=cfg["models"][0]["id"],
                  initial_adapter_sha256=cfg["start"]["tasks"]["countdown"]["adapter_sha256"],
                  generation=cfg["generation"], train=cfg["train"], loss=cfg["loss"],
                  global_groups=cfg["global_groups"], cases={}, launches={})
    results = report["cases"]
    started = perf_counter()
    for case, size in CASES.items():
        tick = perf_counter()
        launch = report["launches"][case] = dict(world_size=size, log=f"{case}/launch.log")
        _write(output, report)
        try:
            code = _launch(root, case, size)
            seconds = perf_counter() - tick
            launch.update(exit_code=code, seconds=seconds, gpu_hours=seconds*size/3600)
            if code:
                raise RuntimeError(f"{case} exited {code}. See {root / case / 'launch.log'}")
            result = summarize(root / case, cfg, size)
            results[case] = result
            compare(results)
            if case.startswith("scale-"):
                print(f"{case} rollout={result['rollout_tokens_per_second']:.2f} "
                      f"e2e={result['e2e_tokens_per_second']:.2f} speedup={result['speedup']:.3f}", flush=True)
            else:
                print(f"{case} backward_probe_tokens_per_second={result['train_tokens_per_second']:.2f}",
                      flush=True)
        except Exception as error:
            failures = [json.loads(p.read_bytes()) for p in (root / case).glob("failure-*.json")]
            oom = any(r["error"] == "OutOfMemoryError" for r in failures)
            report.update(status="OOM" if oom else "FAILED", failed_case=case, failures=failures,
                          error=str(error))
            raise
        finally:
            report.update(wall_s=perf_counter()-started,
                          gpu_hours=sum(r.get("gpu_hours", 0) for r in report["launches"].values()))
            _write(output, report)
            if report["status"] != "RUNNING":
                print(f"report={output}\nprofile_ddp={report['status']}", flush=True)
    report.update(status="PASS", four_gpu_allocation_hours=report["wall_s"]*4/3600)
    _write(output, report)
    print(f"report={output}\nprofile_ddp=PASS", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/profile.yaml"))
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled")
    if args.worker:
        _worker(args.worker, args.case)
    else:
        run(args.config)


if __name__ == "__main__":
    main()
