"""Exercise the collective on CPU workers without claiming GPU/NCCL acceptance."""

from datetime import timedelta
import os
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.check_nccl import check_sum


def cpu_worker(rank, size, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=size,
                            timeout=timedelta(seconds=60))
    try:
        expected = 3 if size == 2 else 10
        if check_sum(torch.device("cpu")) != [expected] * size:
            raise AssertionError("Incorrect gathered result")
    finally:
        dist.destroy_process_group()


class CollectiveTest(unittest.TestCase):
    def test_two_and_four_workers(self):
        for size in (2, 4):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as scratch:
                path = Path(scratch) / "rendezvous"
                uri = "file:///" + str(path).replace("\\", "/") if os.name == "nt" else path.as_uri()
                mp.spawn(cpu_worker, args=(size, uri), nprocs=size, join=True)
