# Toolkit reference

[Setup](../GETTING_STARTED.md) · [Source](../src/hpc_portability/) · [Tests](../tests/test_audit.py) · [CPU and MPS comparison](../validation/heat-audit.md)

The package exposes six commands and six Python functions. Install from the repository root with `python -m pip install .`. NumPy is the core dependency. Install a suitable PyTorch build for accelerator discovery, backend checks or the optional heat comparison.

## Command behavior

| Exit | Meaning | Where to look |
|---:|---|---|
| 0 | Command completed successfully | JSON on stdout |
| 1 | Completed check missed a numerical or capacity criterion | JSON on stdout |
| 2 | Invalid input, missing capability or handled runtime failure | stderr, JSON for handled errors and text for argument errors |

Use `--help` on any command. A failed capacity check and a missing directory have different exit codes. The [heat verification script](../scripts/verify_heat.py) has its own reporting convention.

## Inspect and select

```bash
hpc-inspect
hpc-device --device auto
hpc-backend --device cpu
```

| Python call | Returns |
|---|---|
| `inspect_system()` | OS, architecture, software versions, HIP build, MPS build flag, visible devices, backend names and scheduler hints |
| `select_device(request="auto", *, local_rank=None, info=None)` | One device string or a ValueError |
| `select_backend(device, *, info=None)` | One PyTorch backend name or a ValueError |

An MPS build flag of null means PyTorch is absent. A true flag indicates build support. Look for `mps` in `devices` to check runtime availability. CPU visibility remains available with NumPy alone. Scheduler hints reflect job environment variable names.

Auto selection tries CUDA, XPU, MPS and CPU in order. ROCm uses the CUDA interface. The CLI uses `--local-rank` as a visible ordinal for unindexed CUDA or XPU requests. It defaults to zero. Explicit indices take precedence. The caller supplies the mapping. See [device masking](05.md).

```python
from hpc_portability import inspect_system, select_device
info = inspect_system()
print(select_device("cpu", info=info))
```

The backend policy considers Gloo for CPU, NCCL for CUDA and XCCL for XPU. It offers no MPS recommendation. The CPU backend command requires a Gloo-enabled PyTorch build. No workers are launched.

## Preflight

```bash
hpc-preflight --device cpu --directory . --min-bytes 1048576
```

`preflight(request="auto", *, directory=".", min_bytes=0, distributed=False, local_rank=None)` writes a small temporary file, synchronizes it, removes it and reports available space. The directory must exist. The threshold is an integer count of bytes. Filesystem free space can exceed the user's remaining quota.

The two-by-two matrix product uses NumPy on CPU and PyTorch on accelerators. Inspect `matmul`, `engine` and `capacity_ok` separately. Adding `--distributed` checks backend availability. The result explicitly records `collective_tested: false`. For a communication test see [chapter 14](14.md).

## Compare fields

```bash
hpc-validate reference.npy candidate.npy --atol 1e-6 --rtol 1e-5
```

`compare(reference, candidate, *, atol, rtol)` accepts equal, nonempty shapes and real float16, float32 or float64 elements. Use trusted single-array NPY files. Archives and pickled objects are rejected. Both arrays and temporary float64 workspaces must fit in memory. Choose finite, nonnegative tolerances in advance. Align coordinates, units and masks before comparison.

```python
import numpy as np
from hpc_portability import compare
r = compare(np.array([0., 100.]), np.array([2e-6, 100.0008]),
            atol=1e-6, rtol=1e-5)
assert r["first_failed_index"] == [0]
assert r["worst_index"] == [1]
```

| Result | Interpretation |
|---|---|
| `ok`, `mismatches` | All entries passed, and number outside the [mixed tolerance](03.md) |
| `first_failed_index` | First failing zero-based position in C order, null when all entries pass |
| `worst_index`, `max_abs` | First position attaining the maximum absolute difference, and its magnitude |
| `rmse`, `relative_l2` | Root mean square error and error norm divided by reference norm. The latter is null for an all-zero reference. |

A scalar index is an empty list. If either field contains NaN or infinity, the report returns false with counts, input dtypes, tolerances and shape. It omits difference statistics. For extreme magnitudes, rescale both fields and the absolute tolerance consistently if arithmetic exceeds float64 range.

## Analyze scaling

```bash
hpc-scaling benchmarks/strong.csv --mode strong
hpc-scaling benchmarks/weak.csv --mode weak
```

`scaling_table(rows, mode="strong")` takes pairs of positive integer worker counts and finite positive seconds. The CLI requires an explicit mode and the header `workers,seconds`. At least two worker counts are required. Keep separate files for each protocol.

```python
from hpc_portability import scaling_table
rows = scaling_table([(2, 59), (2, 61), (8, 20)])
assert rows[0]["seconds"] == 60
assert rows[1]["efficiency"] == 0.75
```

The smallest worker count sets the baseline. Each row includes the median in `seconds`, range endpoints in `min_seconds` and `max_seconds`, and the number of trials in `repeats`. The range describes observed variation. One observation cannot establish repeatability. Only strong scaling reports speedup. See [the formulas](19.md).
