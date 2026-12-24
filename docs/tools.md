# Toolkit reference

[Home](../README.md) · [Python source](../src/hpc_portability/) · [Example runs](../GETTING_STARTED.md)

Commands emit JSON to stdout. Exit 0 means success, 1 means a numerical or capacity check failed, and 2 indicates invalid input or a runtime error. Read stderr for diagnostics. Argument parsing uses standard argparse messages. Run each command with --help for flags.

| Example | Behavior |
|---|---|
| `hpc-inspect` | Lists CPU and PyTorch-visible devices. Without PyTorch only CPU is reported. Scheduler hints reflect job environment variables. |
| `hpc-device --device cuda --local-rank 1` | Selects visible cuda:1 or errors. Auto prefers CUDA, XPU, MPS, then CPU. An explicit index takes precedence. |
| `hpc-backend --device cpu` | Checks Gloo for CPU, NCCL interface for CUDA and XCCL for XPU. MPS has no recommendation. No group is initialized. |
| `hpc-preflight --device cpu --min-bytes 1024` | Writes, syncs and removes a temporary file. Checks free space and a two-by-two product. CPU uses NumPy. Add --distributed for a backend build check. |
| `hpc-validate a.npy b.npy --atol 1e-8 --rtol 1e-5` | Loads trusted real float arrays without pickle. Requires identical nonempty shapes. NaN or infinity fails. The first field determines relative scale. |
| `hpc-scaling benchmarks/weak.csv --mode weak` | Reads workers,seconds pairs. See [formulas](../benchmarks/README.md). |

## Python API

```python
from hpc_portability import compare, scaling_table, inspect_system, select_device
import numpy as np

info = inspect_system()
device = select_device("cpu", info=info)
result = compare(np.array([1.0]), np.array([1.000001]), atol=1e-5, rtol=0)
rows = scaling_table([(2, 60), (8, 20)], mode="strong")
assert result["ok"] and rows[-1]["efficiency"] == 0.75
```

The package also exports select_backend(device) and preflight(request, directory="."). The validator loads both arrays into memory. It cannot check grid alignment, units or provenance. Relative L2 is null for an all-zero reference. A passing comparison requires every element to pass the [mixed tolerance test](03.md).
