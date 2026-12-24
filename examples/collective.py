"""Two or more local CPU workers. Run with torchrun."""

import torch
import torch.distributed as dist
from datetime import timedelta

dist.init_process_group("gloo", timeout=timedelta(seconds=45))
try:
    n = dist.get_world_size()
    if n < 2:
        raise ValueError("Launch at least two workers")
    x = torch.tensor([dist.get_rank() + 1], dtype=torch.int64)
    dist.all_reduce(x)
    if x.item() != n * (n + 1) // 2:
        raise ArithmeticError("Unexpected collective result")
    if dist.get_rank() == 0:
        print(f"{n} ranks, sum = {x.item()}")
finally:
    dist.destroy_process_group()
