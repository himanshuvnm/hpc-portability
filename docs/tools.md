# Toolkit reference

[Setup](../GETTING_STARTED.md) · [Source](../src/hpc_portability/) · [References](references.md) · [Tests](../tests/) · [CPU and MPS comparison](../validation/heat-audit.md)

The package exposes six core commands, six public Python functions and three reporting commands. Install from the repository root with `python -m pip install .`. NumPy is the core dependency. Install a suitable PyTorch build for accelerator discovery, backend checks or the optional heat comparison.

## hpc-audit

```bash
trial=$(mktemp -d)
hpc-audit --device cpu --directory "$trial" --min-bytes 1048576 --output "$trial/source.json"
```

Use a fresh output name on each system. The default device is `auto`. Select `cpu` for NumPy or an explicit accelerator such as `mps` for PyTorch. The directory defaults to the current directory and the minimum free space defaults to zero. Use the intended job filesystem and a realistic threshold. The probe writes a temporary file there. The snapshot is saved separately at the requested output path.

The [solver](../src/hpc_portability/heat.py) runs 164 float32 steps on 64 cells. The maximum absolute error against the [discrete sine mode](21.md) must be at most 1e-5. The continuous error is informational. A pass also requires the matrix product, temporary write and capacity check. No collective runs. Backend availability is advisory. The audit does not trace kernel placement or disable framework fallback.

## hpc-diff

```bash
hpc-diff source.json target.json --output changes.json
```

Supply two saved audit files in source-to-target order. The comparison includes software versions, device and backend inventory, scheduler hints, execution choices, capacity thresholds and check outcomes. Timestamps, raw free bytes and numerical error magnitudes are excluded from the change list. Inspect the individual reports for those values. Exit 0 means the comparison completed. Review both pass flags even when the change list is empty. For field comparisons use [hpc-validate](#hpc-validate).

## hpc-report

```bash
hpc-report source.json --output report.html
```

Open the HTML locally. It contains no external resources. A dash denotes an unavailable value. Review platform details, build versions, timestamps and disk capacity before sharing. The report records no usernames, job IDs or filesystem paths by design.

All three tools write to standard output when `--output` is omitted and refuse to overwrite files. The audit returns 1 for a completed failed check and still records the result. Handled input or execution errors return 2 with a diagnostic on stderr. The two readers expect `hpc-portability/audit-1` JSON from this toolkit.

## Command behavior

The table below applies to the six core commands.

| Exit | Meaning | Where to look |
|---:|---|---|
| 0 | Command completed successfully | JSON on stdout |
| 1 | Completed check missed a numerical or capacity criterion | JSON on stdout |
| 2 | Invalid input, missing capability or handled runtime failure | stderr, JSON for handled errors and text for argument errors |

Use `--help` on any command. A failed capacity check and a missing directory have different exit codes. The [heat verification script](../scripts/verify_heat.py) has its own reporting convention.

## hpc-inspect

```bash
hpc-inspect
```

`inspect_system()` reports the OS, architecture, software versions, HIP build, MPS build flag, visible devices, backend names and scheduler hints. Scheduler hints come from job environment variable names.

An MPS build flag of null means PyTorch is absent. A true flag indicates build support. Look for `mps` in `devices` to check runtime availability. CPU visibility remains available with NumPy alone.

**Further reading** · [PyTorch MPS build and availability](https://docs.pytorch.org/docs/stable/notes/mps.html)

## hpc-device

```bash
hpc-device --device auto
```

`select_device(request="auto", *, local_rank=None, info=None)` returns a device string or raises `ValueError`. Auto selection tries CUDA, XPU, MPS and CPU in order. ROCm uses the CUDA interface. The CLI uses `--local-rank` as a visible ordinal for unindexed CUDA or XPU requests. It defaults to zero. Explicit indices take precedence. The caller supplies the mapping.

```python
from hpc_portability import inspect_system, select_device
info = inspect_system()
print(select_device("cpu", info=info))
```

**Further reading** · [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html) · [Device visibility](05.md)

## hpc-backend

```bash
hpc-backend --device cpu
```

`select_backend(device, *, info=None)` returns a backend name or raises `ValueError`. The backend policy considers Gloo for CPU, NCCL for CUDA and XCCL for XPU. It offers no MPS recommendation. The CPU backend command requires a Gloo-enabled PyTorch build. No workers are launched.

**Further reading** · [PyTorch distributed communication](https://docs.pytorch.org/docs/stable/distributed.html) · [Collective tests](14.md)

## hpc-preflight

```bash
hpc-preflight --device cpu --directory . --min-bytes 1048576
```

`preflight(request="auto", *, directory=".", min_bytes=0, distributed=False, local_rank=None)` writes a small temporary file, synchronizes it, removes it and reports available space. The directory must exist. The threshold is an integer count of bytes. Filesystem free space can exceed the user's remaining quota.

The two-by-two matrix product uses NumPy on CPU and PyTorch on accelerators. Inspect `matmul`, `engine` and `capacity_ok` separately. Adding `--distributed` checks backend availability. The result explicitly records `collective_tested: false`.

**Further reading** · [Python disk usage](https://docs.python.org/3/library/shutil.html#shutil.disk_usage) · [Storage and I/O](16.md)

## hpc-validate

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
| `ok`, `mismatches` | All entries passed, and number outside the mixed tolerance |
| `first_failed_index` | First failing zero-based position in C order, null when all entries pass |
| `worst_index`, `max_abs` | First position attaining the maximum absolute difference, and its magnitude |
| `rmse`, `relative_l2` | Root mean square error and error norm divided by reference norm. The latter is null for an all-zero reference. |

A scalar index is an empty list. If either field contains NaN or infinity, the report returns false with counts, input dtypes, tolerances and shape. It omits difference statistics. For extreme magnitudes, rescale both fields and the absolute tolerance consistently if arithmetic exceeds float64 range.

**Further reading** · [Mixed tolerances](03.md) · [NumPy allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html) · [Measured heat equation results](../validation/heat-audit.md)

## hpc-scaling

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

The smallest worker count sets the baseline. Each row includes the median in `seconds`, range endpoints in `min_seconds` and `max_seconds`, and the number of trials in `repeats`. The range describes observed variation. One observation cannot establish repeatability. Only strong scaling reports speedup.

**Further reading** · [Efficiency formulas](19.md) · [Cornell CAC scalability notes](https://www.cac.cornell.edu/education/training/stampedejan2015/scalability.pdf) · [Synthetic timing data](../benchmarks/README.md)
