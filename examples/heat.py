"""Periodic heat equation. Compare FTCS, the discrete mode and the exact PDE."""

import argparse
from pathlib import Path
import numpy as np
from hpc_portability.heat import solve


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
