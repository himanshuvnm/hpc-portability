"""Periodic FTCS solver and two reference solutions."""

import numpy as np
from hpc_portability import select_device


def solve(n=128, engine="numpy", precision="float64"):
    if n < 8:
        raise ValueError("Use at least 8 cells")
    x = np.arange(n) / n
    initial = np.sin(2 * np.pi * x)
    steps = (n * n + 24) // 25
    r = 0.01 * n * n / steps
    if engine == "numpy":
        u = initial.astype(precision)
        roll = np.roll
    else:
        import torch

        device = select_device(engine)
        u = torch.as_tensor(initial, device=device, dtype=getattr(torch, precision))
        roll = torch.roll
    for _ in range(steps):
        u = u + r * (roll(u, 1) - 2 * u + roll(u, -1))
    if engine != "numpy":
        u = u.cpu().numpy()
    exact = np.exp(-4 * np.pi**2 * 0.01) * initial
    discrete = (1 - 4 * r * np.sin(np.pi / n) ** 2) ** steps * initial
    return u, discrete, exact
