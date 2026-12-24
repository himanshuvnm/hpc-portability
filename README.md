# HPC Portability

**Himanshu Singh** · [Portfolio](https://himanshuvnm.github.io/) · [HPC for Scientific AI](https://github.com/himanshuvnm/hpc-for-scientific-ai)

[Get started](GETTING_STARTED.md) · [25 handbook notes](PORTABILITY_MAP.md) · [Software](docs/tools.md) · [Validation](validation/README.md) · [Glossary](TERMINOLOGY.md)

**When a scientific workload moves to another system, what evidence shows that it still works?** This Python toolkit checks device visibility, compares numerical fields and computes scaling efficiency. A periodic heat equation provides a small example with two independent mathematical checks.

![Execution, field agreement and accuracy](figures/verification.svg)

## A port can agree exactly and still have numerical error

On a 128-cell grid, the NumPy and PyTorch CPU runs agreed at every entry. Both missed the exact solution of the differential equation by about $2.66\times 10^{-5}$ in maximum absolute error. Refining the grid reduced that error by roughly a factor of four.

| Cells | Error against the discrete mode | Error against the continuous solution |
|---:|---:|---:|
| 64 | 3.44e-15 | 1.066e-4 |
| 128 | 1.72e-14 | 2.663e-5 |
| 256 | 1.42e-14 | 6.673e-6 |

[Derivation, CPU environment and reproduction commands](validation/README.md)

## Run locally

From the repository root with Python 3.10 or newer on Linux or macOS, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
hpc-preflight --device cpu
python examples/heat.py reference.npy
python examples/heat.py candidate.npy --precision float32
hpc-validate reference.npy candidate.npy --atol 1e-5 --rtol 1e-5
hpc-scaling benchmarks/strong.csv --mode strong
```

Use fresh output names on subsequent runs. The comparison above changes precision on the CPU. For a hardware migration, keep precision fixed and [change the engine](GETTING_STARTED.md).

## Software

| Command | Evidence |
|---|---|
| `hpc-inspect` | Python, NumPy, optional PyTorch, visible devices and scheduler hints |
| `hpc-device` | Device choice or explicit rejection of an unavailable target |
| `hpc-backend` | Candidate communication backend in the installed PyTorch build |
| `hpc-preflight` | Local matrix product, output write and filesystem free space |
| `hpc-validate` | Pointwise acceptance, worst index, maximum error, RMSE and relative L2 |
| `hpc-scaling` | Median wall times and strong or weak efficiency |

## Choose a starting point

- **Moving a workload** — [Migration protocol](docs/23.md), [scheduler templates](platforms/README.md) and [acceptance checklist](docs/25.md)
- **Debugging a distributed job** — [Launchers](docs/13.md), [communication backends](docs/14.md) and [troubleshooting](docs/24.md)
- **Assessing performance** — [Scaling example](benchmarks/README.md), [performance portability](docs/18.md) and [profiling](docs/20.md)

## Validation scope

Linux CPU tests cover the toolkit and the manufactured heat problem. Accelerator choices are tested with simulated visibility records. Hardware runs on CUDA, ROCm, XPU and MPS and scheduler submissions remain unverified. The optional two-worker Gloo example needs permission for local networking. See the [validation record](validation/README.md).

[From Aurora to ROAR](case-studies/README.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md) · [Citation](CITATION.cff)
