"""Check a single-node NCCL SUM using the GPUs assigned to torchrun."""

from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist


ROOT = Path(__file__).resolve().parents[1]


def check_sum(device: torch.device) -> list[int]:
    rank = dist.get_rank()
    size = dist.get_world_size()
    value = torch.tensor([rank + 1], dtype=torch.int64, device=device)
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    # Collect each rank's observed answer before any worker can report success.
    observed = [torch.empty_like(value) for _ in range(size)]
    dist.all_gather(observed, value)
    values = [item.item() for item in observed]
    expected = size * (size + 1) // 2
    if values != [expected] * size:
        raise RuntimeError(f"Expected {expected} on every rank, got {values}")
    return values


def main() -> None:
    size = int(os.environ.get("WORLD_SIZE", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if size not in (2, 4) or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != size:
        raise RuntimeError("Launch on one node with torchrun --standalone --nproc-per-node=2 or 4")
    if not 0 <= local_rank < size or torch.cuda.device_count() < size:
        raise RuntimeError(f"Need {size} visible GPUs in this allocation; got {torch.cuda.device_count()}")
    if not dist.is_nccl_available():
        raise RuntimeError("The active PyTorch build has no NCCL backend")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        rank = dist.get_rank()
        values = check_sum(device)
        print(f"rank={rank} local_rank={local_rank} device={device} sum={values[rank]}", flush=True)
    finally:
        dist.destroy_process_group()

    if rank == 0:
        output = ROOT / "artifacts" / "nccl"
        output.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(prefix=f"world-{size}-", dir=output)) / "report.json"
        record = {"backend": "nccl", "world_size": size, "sums_by_rank": values,
                  "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
                  "nccl_version": torch.cuda.nccl.version()}
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"report={path}\nworld_size={size} nccl_status=PASS", flush=True)


if __name__ == "__main__":
    main()
