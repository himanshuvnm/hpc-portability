"""Periodic heat equation. Compare FTCS, the discrete mode and the exact PDE."""

import argparse
from pathlib import Path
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--engine", default="numpy", help="numpy or explicit PyTorch device")
    p.add_argument("--precision", choices=["float32", "float64"], default="float64")
    p.add_argument("--cells", type=int, default=128)
    a = p.parse_args()
    u, d, e = solve(a.cells, a.engine, a.precision)
    with a.output.open("xb") as f:
        np.save(f, u)
    for label, ref in [("discrete", d), ("PDE", e)]:
        print(label, "max absolute error", float(np.max(np.abs(u - ref))))
