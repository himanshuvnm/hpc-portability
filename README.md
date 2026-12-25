![HPC Portability — A Python toolkit and technical handbook](figures/hpc_portability_banner.svg)

# HPC Portability

**[Himanshu Singh](https://himanshuvnm.github.io/)** · Python 3.10+ · NumPy core · Optional PyTorch

[Quick start](#quick-start) · [Software](#software-toolkit) · [Scientific validation](#scientific-validation) · [Scaling](#scaling) · [Handbook](#technical-handbook) · [Glossary](TERMINOLOGY.md)

**When a scientific workload moves to another system, how do you know the results still hold?** This repository provides six core commands and three reporting tools for inspecting the execution environment, comparing numerical fields and analyzing scaling. The accompanying handbook covers the hardware, software and mathematics behind those checks.

A small example shows why the distinction matters. On a 128-cell grid, NumPy and PyTorch on CPU produced identical temperature fields. Both differed from the analytical solution by about $2.66 \times 10^{-5}$ at the worst grid point. Agreement between two implementations answered only part of the question.

## Quick start

Use Python 3.10 or newer on Linux or macOS. Check `python3 --version` first. If it reports 3.9 and you have Python 3.12 installed, use `python3.12 -m venv .venv` for the first command. Choose a fresh environment directory if an older environment already exists.

Run the CPU example from the repository root. It requires no accelerator, scheduler allocation or external dataset.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
hpc-inspect
hpc-preflight --device cpu
```

Run the same heat problem in two precisions. A fresh temporary directory keeps the outputs from successive trials separate.

```bash
trial=$(mktemp -d)
python examples/heat.py "$trial/ref.npy" --precision float64
python examples/heat.py "$trial/test.npy" --precision float32
hpc-validate "$trial/ref.npy" "$trial/test.npy" --atol 1e-5 --rtol 1e-5
```

Look for `"ok": true`, then inspect `max_abs` and `worst_index`. The tolerances apply to this example. For a device comparison, hold precision fixed and [change the execution engine](GETTING_STARTED.md). For an application of your own, choose tolerances from the required scientific accuracy before inspecting the candidate.

## Software toolkit

[Run an audit](#run-a-local-audit) · [All nine commands](#command-directory) · [Python API](#python-api) · [Source code](src/hpc_portability/) · [Tests](tests/)

[![Apple Silicon MPS heat equation audit. All 64 cells passed. Maximum absolute error against the discrete solution was 8.45e-8.](figures/toolkit_audit.svg)](validation/apple-mps-audit.html)

**[Apple Silicon report](validation/apple-mps-audit.html)** · Download the HTML to view it offline. The MPS run passed the absolute tolerance of `1e-5` against the discrete solution. The [three-grid study](validation/heat-audit.md#apple-silicon) compares CPU and MPS fields directly.

### Run a local audit

After [installation](#quick-start), run the CPU example below. Open the printed path in your browser.

```bash
trial=$(mktemp -d)
hpc-audit --device cpu --directory "$trial" --output "$trial/audit.json" &&
hpc-report "$trial/audit.json" --output "$trial/report.html" &&
echo "$trial/report.html"
```

For Apple Silicon with PyTorch, change `--device cpu` to `--device mps`. The audit checks one process. Distributed communication requires a separate [collective test](docs/14.md).

### Command directory

Select a command for examples or a function for its implementation.

| Command | What it does | Python source |
|---|---|---|
| [`hpc-audit`](docs/tools.md#hpc-audit) | Run local checks and save a JSON snapshot. | [`capture()`](src/hpc_portability/audit.py#L18) |
| [`hpc-diff`](docs/tools.md#hpc-diff) | Compare devices, software and check results. | [`differences()`](src/hpc_portability/audit.py#L57) |
| [`hpc-report`](docs/tools.md#hpc-report) | Turn one snapshot into an offline HTML report. | [`render()`](src/hpc_portability/report.py#L17) |
| [`hpc-inspect`](docs/tools.md#hpc-inspect) | List visible devices, versions and scheduler hints. | [`inspect_system()`](src/hpc_portability/runtime.py#L18) |
| [`hpc-device`](docs/tools.md#hpc-device) | Select a device by name or local rank. | [`select_device()`](src/hpc_portability/runtime.py#L58) |
| [`hpc-backend`](docs/tools.md#hpc-backend) | Check PyTorch communication backend support. | [`select_backend()`](src/hpc_portability/runtime.py#L88) |
| [`hpc-preflight`](docs/tools.md#hpc-preflight) | Test matrix multiplication, file writes and free space. | [`preflight()`](src/hpc_portability/runtime.py#L99) |
| [`hpc-validate`](docs/tools.md#hpc-validate) | Compare two fields against specified tolerances. | [`compare()`](src/hpc_portability/metrics.py#L9) |
| [`hpc-scaling`](docs/tools.md#hpc-scaling) | Compute scaling efficiency from median times. | [`scaling_table()`](src/hpc_portability/metrics.py#L70) |

[Command reference](docs/tools.md) · [Architecture of the six core commands](figures/software_architecture.svg) · [Validation](validation/heat-audit.md) · [References](docs/references.md)

### Python API

```python
import numpy as np
from hpc_portability import compare, scaling_table

reference = np.array([0.0, 1.0])
candidate = np.array([2e-9, 1.000001])
report = compare(reference, candidate, atol=1e-8, rtol=1e-5)
assert report["ok"]

rows = scaling_table([(2, 60), (8, 20)], mode="strong")
assert rows[-1]["efficiency"] == 0.75
```

## What changes during a port?

A workload is portable across a stated set of systems when each system can execute it under defined correctness, accuracy and performance requirements. Specify the input, algorithm, precision, output and acceptance tests before changing systems.

![Ten dimensions grouped by build and deployment, execution, and evaluation](figures/portability_dimensions.svg)

Consider moving a training job between clusters. The target scheduler may allocate the requested number of GPUs while the launcher assigns two workers to the same device. The job can still produce a loss curve. Checking process placement before timing the run helps explain poor throughput and unexpected memory pressure.

<details>
<summary><strong>Execution stack and accelerator ecosystems</strong></summary>

![A scheduler allocates resources, a launcher starts workers and the application uses a framework, runtime and communication backend](figures/execution_stack.svg)

A scheduler such as Slurm or PBS manages resources. A launcher starts processes. A distributed backend implements operations such as all-reduce. A training strategy determines which tensors move between workers and when.

| Example target | Software ecosystem | PyTorch device | Collective interface considered here |
|---|---|---|---|
| NVIDIA GPU | CUDA | `cuda` | NCCL |
| AMD GPU | ROCm | `cuda` | NCCL API backed by RCCL |
| Intel GPU | oneAPI | `xpu` | XCCL |
| Apple GPU | Metal | `mps` | Single-process scope |
| CPU | Host libraries | `cpu` | Gloo |

These are possible configurations. Inspect the installed build and verify the actual operation. For example, the CUDA device string alone cannot distinguish an AMD build from an NVIDIA build. Check the HIP field reported by the inspector.

[Device visibility](docs/05.md) · [PyTorch backends](docs/14.md) · [Scheduler examples](platforms/README.md) · [References](docs/references.md)

</details>

## Scientific validation

The [reference solver](src/hpc_portability/heat.py) advances the heat equation on a periodic unit interval. With initial data $u(x,0)=\sin(2\pi x)$, the exact solution is

$$
u_t=u_{xx}, \qquad u(x,t)=e^{-4\pi^2 t}\sin(2\pi x).
$$

The code uses forward Euler in time and a centered second difference in space (FTCS). The initial sine wave is also an eigenvector of the discrete update. Its known amplification factor gives a second reference that isolates the implementation of the scheme.

![Exact and numerical fields overlap. The pointwise error peaks near one quarter and three quarters of the domain. Maximum error decreases approximately as the inverse square of grid resolution.](figures/heat_equation_validation.svg)

*NumPy CPU, float64, final time 0.01. Panel (a) displays every fourth numerical value. Panel (b) uses all 128 grid points. The dashed line in (c) is a reference slope.*

| Cells | Maximum error against discrete mode | Maximum error against continuous solution |
|---:|---:|---:|
| 32 | 3.33e-16 | 4.270e-4 |
| 64 | 3.44e-15 | 1.066e-4 |
| 128 | 1.72e-14 | 2.663e-5 |
| 256 | 1.42e-14 | 6.673e-6 |
| 512 | 2.70e-13 | 1.669e-6 |

Doubling the cell count reduces the continuous error by approximately four. Here the time step decreases with the square of the grid spacing. The first-order time error and second-order spatial error therefore have the same asymptotic order under refinement.

[Derivation and CPU environment](validation/README.md) · [Regenerate this figure](scripts/generate_heat_equation_figure.py)

<details>
<summary><strong>How the validator decides whether two fields agree</strong></summary>

Let $a$ denote the reference field and $b$ the candidate field.
Numerical agreement requires the following componentwise inequality
to hold for every index $i$.

$\displaystyle \qquad |b_i-a_i| \leq \tau_{\mathrm{abs}} + \tau_{\mathrm{rel}}\,|a_i|.$

The absolute term controls the comparison near zero. Swapping the inputs changes the relative scale. The report also includes the relative error $\lVert b-a\rVert_2/\lVert a\rVert_2$ whenever the reference norm is positive. For an all-zero reference this entry is null.

A small aggregate error can conceal a localized discrepancy. Inspect the worst index and check the grid ordering, units and masks. For stochastic workloads, define the relevant distributional quantities and repeat trials. An elementwise test alone cannot establish statistical equivalence.

</details>

## Scaling

**The timing files are synthetic.** They illustrate how the choice of baseline and work allocation changes the interpretation of a scaling result.

```bash
hpc-scaling benchmarks/strong.csv --mode strong
hpc-scaling benchmarks/weak.csv --mode weak
```

![Synthetic scaling data show threefold strong speedup from two to eight workers, with 75 percent strong and about 91 percent weak efficiency at eight workers.](figures/performance_scaling.svg)

Let $T_p$ denote the median wall time at $p$ workers and $q$ the smallest worker count in the file. The two protocols answer different questions.

| Protocol | Quantity held fixed | Efficiency |
|---|---|---|
| Strong | Total problem size | $qT_q/(pT_p)$ |
| Weak | Work per worker | $T_q/T_p$ |

The strong example takes 60 seconds on two workers and 20 seconds on eight. Speedup is $60/20=3$ against the two-worker baseline. The worker count quadrupled, so efficiency is $3/4=75\%$. The weak example grows the total problem and gives $60/66\approx90.9\%$ efficiency.

For distributed training, record the global batch, accumulation steps and data-parallel degree. Holding the local batch constant as the worker count grows can change the optimization problem as well as throughput.

<details>
<summary><strong>Performance portability across hardware families</strong></summary>

Scaling compares resource counts. Performance portability compares efficiencies across a declared set of platforms. For positive efficiencies $e_i$ on all $m$ targets, the [Pennycook–Sewall–Lee metric](https://arxiv.org/abs/1611.07409) uses the harmonic mean

$\displaystyle \qquad P = \frac{m}{\displaystyle\sum_{i=1}^{m}\frac{1}{e_i}}.$

The metric assigns zero when a required platform is unsupported. An unmeasured target leaves the evidence incomplete. Document each efficiency denominator and publish the individual values. The scaling command computes within-system efficiencies only.

</details>

[Timing protocol](benchmarks/README.md) · [Regenerate this figure](scripts/generate_scaling_figure.py) · [Profiling](docs/20.md)

## Migration workflow

![Freeze inputs, verify software builds, compare device outputs, test collectives and time a fixed workload](figures/migration_workflow.svg)

At each transition, save the command, environment, requested resources and output comparison. If a test fails, repeat the smallest change that triggered it. A successful backend probe still needs a real collective test. A successful temporary write still needs a checkpoint restore test.

[Migration protocol](docs/23.md) · [Troubleshooting](docs/24.md) · [Acceptance checklist](docs/25.md)

## Technical handbook

The [portability map](PORTABILITY_MAP.md) connects 25 short technical notes. Expand a section to open individual chapters.

<details>
<summary><strong>Foundations</strong></summary>

1. [What portability means](docs/01.md)
2. [Scientific equivalence](docs/02.md)
3. [Numerical acceptance](docs/03.md)

</details>

<details>
<summary><strong>Hardware architecture</strong></summary>

4. [Compute nodes and placement](docs/04.md)
5. [Accelerators and visibility](docs/05.md)
6. [Memory and data movement](docs/06.md)
7. [Interconnect topology](docs/07.md)

</details>

<details>
<summary><strong>Software architecture</strong></summary>

8. [Software environments](docs/08.md)
9. [Accelerator ecosystems](docs/09.md)
10. [Compilers and binary interfaces](docs/10.md)
11. [Containers and host integration](docs/11.md)

</details>

<details>
<summary><strong>Distributed execution</strong></summary>

12. [Resource allocation](docs/12.md)
13. [Launching processes](docs/13.md)
14. [Communication backends](docs/14.md)
15. [Distributed training](docs/15.md)
16. [Storage and parallel I/O](docs/16.md)

</details>

<details>
<summary><strong>Performance and scientific validation</strong></summary>

17. [Floating-point precision](docs/17.md)
18. [Performance portability](docs/18.md)
19. [Strong and weak scaling](docs/19.md)
20. [Profiling and bottlenecks](docs/20.md)
21. [Scientific validation](docs/21.md)

</details>

<details>
<summary><strong>Engineering practice</strong></summary>

22. [Designing portable software](docs/22.md)
23. [Migration protocol](docs/23.md)
24. [Troubleshooting a port](docs/24.md)
25. [Acceptance checklist](docs/25.md)

</details>

## Verification and development

| Area | Evidence |
|---|---|
| Linux CPU | [CPU tests](tests/test_audit.py), including convergence, tolerance failures and command reports |
| PyTorch CPU | 128-cell float64 comparison and [three-grid float32 verification](validation/heat-audit.md) |
| Distributed execution | Gloo build detected. A local networking restriction blocked the two-worker test. |
| Apple Silicon | [CPU and MPS heat comparison](validation/heat-audit.md#apple-silicon) · zero maximum absolute difference on all three float32 grids |
| Other accelerators | CUDA, ROCm and XPU hardware runs remain unverified. |
| Schedulers | CPU templates for Slurm and PBS. No live allocation tested. |

Run the tests and rebuild the two numerical figures from the repository root. The generated SVG files are already included. Matplotlib is needed only for regeneration.

```bash
make test smoke
python -m pip install matplotlib
python scripts/generate_heat_equation_figure.py
python scripts/generate_scaling_figure.py
```

[Figure provenance](scripts/README.md) · [Tests](tests/test_portability.py) · [CI configuration](.github/workflows/checks.yml) · [Contribution guide](CONTRIBUTING.md) · [Roadmap](ROADMAP.md)

## Forthcoming case study

**[From Aurora to ROAR](case-studies/README.md)** explores the migration of a scientific AI workload between Intel and NVIDIA GPU environments. Technical details will follow manuscript submission, subject to disclosure permissions.

## Author and citation

[Himanshu Singh, Ph.D.](https://himanshuvnm.github.io/) · Applied mathematics, scientific machine learning and high-performance computing

For a teaching-oriented introduction, see [HPC for Scientific AI](https://github.com/himanshuvnm/hpc-for-scientific-ai). For terminology and background, see the [glossary](TERMINOLOGY.md) and [technical references](docs/references.md).

When reporting results, cite the [software version](CITATION.cff) and include the exact commit used.

```bibtex
@software{singh_hpc_portability,
  author  = {Singh, Himanshu},
  title   = {{HPC Portability}},
  version = {0.2.0},
  url     = {https://github.com/himanshuvnm/hpc-portability},
  year    = {2026}
}
```
