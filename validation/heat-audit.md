# Comparing a heat solve across devices

[Solver](../src/hpc_portability/heat.py) · [Driver](../scripts/verify_heat.py) · [Discrete solution](../docs/21.md) · [Linux CPU report](heat-linux-cpu.json)

Each grid uses the same sine initial condition and final time 0.01. NumPy computes the float64 recurrence and the closed-form discrete amplitude. PyTorch executes the recurrence in float32 on CPU and, when requested and available, MPS. The driver checks the output dtype, finite values and pointwise errors. Grid size changes the step count.

## Linux CPU run

| Cells | Steps | NumPy float64 vs discrete | PyTorch float32 vs discrete | PyTorch float32 vs continuous |
|---:|---:|---:|---:|---:|
| 64 | 164 | 3.44e-15 | 8.45e-8 | 1.07e-4 |
| 128 | 656 | 1.72e-14 | 2.86e-7 | 2.64e-5 |
| 256 | 2,622 | 1.42e-14 | 5.84e-6 | 1.93e-6 |

Entries are maximum absolute differences for one run on Linux x86-64, Python 3.12.16, NumPy 2.3.5 and PyTorch 2.16.0+cpu. At 256 cells the float32 solution is closer to the continuous field than to the discrete prediction. Arithmetic and discretization errors partly cancel. Keep both comparisons when assessing another device.

## Apple Silicon

On macOS arm64 with Python 3.12.13, NumPy 2.5.5 and PyTorch 2.16.0, both CPU and MPS preflight checks passed. The 42 local tests also passed. The [matched run](heat-apple-mps.json) used float32 on both devices with generic MPS fallback disabled.

| Cells | Steps | CPU vs MPS | Either device vs discrete mode | Either device vs continuous solution |
|---:|---:|---:|---:|---:|
| 64 | 164 | 0 | 8.45e-8 | 1.07e-4 |
| 128 | 656 | 0 | 2.86e-7 | 2.64e-5 |
| 256 | 2,622 | 0 | 5.84e-6 | 1.93e-6 |

All three error columns report maximum absolute differences. The final fields agreed at all 448 sampled grid points. Both devices met the discrete-mode tolerance on each grid. The continuous error includes the effect of discretization, which both implementations share.

This single-process run checks numerical agreement for this solver and configuration. It does not measure speedup, trace individual kernels or establish repeatability across runs.

## Repeat in an installed PyTorch environment

```bash
trial=$(mktemp -d)
python scripts/verify_heat.py --target cpu --output "$trial/cpu.json"
```

On a Mac with a compatible PyTorch installation, run the matched experiment below. It includes a CPU baseline from that same process.

```bash
trial=$(mktemp -d)
python scripts/verify_heat.py --target mps --output "$trial/mps.json"
```

The MPS run sets the [generic CPU fallback switch](https://docs.pytorch.org/docs/stable/mps_environment_variables.html) to zero before PyTorch import. Only the numerical recurrence runs on the requested device. Reference calculations and output checks run on the host. This is a correctness check, not a timing study or a kernel trace.

## Decision rule

The NumPy recurrence must agree with the discrete prediction within 1e-11 absolute error. Each PyTorch field must agree with it within 1e-5 absolute error. The CPU-to-MPS check additionally uses the CPU field as reference with absolute and relative tolerances of 1e-5 each. These thresholds apply to this small example and were set before the target run. The continuous error is reported separately because it includes discretization.

The JSON path must be new. Exit 0 means all requested checks passed, 1 records a failed numerical criterion and 2 signals a runtime or input error. Exit 3 means the CPU checks passed but the requested MPS device was unavailable. A runtime error may leave no report. A report with only CPU trials provides no MPS evidence.

The Linux development host exposed CPU only. Two local Gloo workers could not initialize the TCP transport under the host's socket restrictions. Multi-process validation remains open.
