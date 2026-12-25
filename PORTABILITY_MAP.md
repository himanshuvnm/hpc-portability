# Portability map

[Repository](README.md) · [Install](GETTING_STARTED.md) · [Commands and Python API](docs/tools.md) · [Glossary](TERMINOLOGY.md) · [Sources](docs/references.md)

## Start with a task

| Goal | Reading path | First check |
|---|---|---|
| Move a solver to a second device | [Baseline](docs/01.md) → [Visibility](docs/05.md) → [Migration](docs/23.md) | Record the actual device on each host. |
| Explain a field mismatch | [Acceptance](docs/03.md) → [Precision](docs/17.md) → [Heat equation](docs/21.md) | Compare a common grid against a known solution. |
| Diagnose a stalled job | [Launcher](docs/13.md) → [Backend](docs/14.md) → [Troubleshooting](docs/24.md) | Check group membership and the earliest rank error. |
| Compare training runs | [Batch size](docs/15.md) → [Scaling](docs/19.md) → [Profiling](docs/20.md) | Count samples per update before comparing times. |
| Assess a migration claim | [Observable](docs/02.md) → [Efficiency](docs/18.md) → [Checklist](docs/25.md) | Identify the exact decision and the evidence it needs. |

Examples use the repository root as the working directory after installation. Python blocks run independently. Shell examples involving accelerators, containers or process groups require the indicated environment. The [validation record](validation/README.md) identifies what was run.

## Foundations

| Note | Practical use |
|---|---|
| [01 · What portability means](docs/01.md) | Specify a workload and the evidence required to accept it. |
| [02 · Scientific equivalence](docs/02.md) | Choose an observable and recognize when it hides an error. |
| [03 · Numerical acceptance](docs/03.md) | Read a tolerance report and diagnose a localized mismatch. |

## Hardware architecture

| Note | Practical use |
|---|---|
| [04 · Compute nodes and placement](docs/04.md) | Check the CPU resources each process can actually use. |
| [05 · Accelerators and visibility](docs/05.md) | Map a worker to a visible accelerator without assuming physical numbering. |
| [06 · Memory and data movement](docs/06.md) | Estimate the memory floor and separate transfers from kernel time. |
| [07 · Interconnect topology](docs/07.md) | Distinguish message startup, payload transfer and topology effects. |

## Software architecture

| Note | Practical use |
|---|---|
| [08 · Software environments](docs/08.md) | Identify the interpreter and software build inside a job. |
| [09 · Accelerator ecosystems](docs/09.md) | Read a framework device name in the context of its runtime. |
| [10 · Compilers and binary interfaces](docs/10.md) | Locate the first incompatible boundary in a compiled extension. |
| [11 · Containers and host integration](docs/11.md) | Separate an image problem from a host integration problem. |

## Distributed execution

| Note | Practical use |
|---|---|
| [12 · Resource allocation](docs/12.md) | Translate a resource request into scheduler-specific directives. |
| [13 · Launching processes](docs/13.md) | Predict the number of processes before starting a distributed run. |
| [14 · Communication backends](docs/14.md) | Distinguish a compiled backend from a working collective. |
| [15 · Distributed training](docs/15.md) | Preserve the training objective when changing the worker count. |
| [16 · Storage and parallel I/O](docs/16.md) | Check that a distributed result can be recovered after a restart. |

## Performance and scientific validation

| Note | Practical use |
|---|---|
| [17 · Floating-point precision](docs/17.md) | Separate arithmetic effects from conditioning and changes in the method. |
| [18 · Performance portability](docs/18.md) | Compare per-platform efficiencies and handle missing results honestly. |
| [19 · Strong and weak scaling](docs/19.md) | Compute speedup from a nonunit baseline and interpret the timing files. |
| [20 · Profiling and bottlenecks](docs/20.md) | Use a performance bound to choose the next measurement. |
| [21 · Scientific validation](docs/21.md) | Verify the heat solver against two independent mathematical predictions. |

## Engineering practice

| Note | Practical use |
|---|---|
| [22 · Designing portable software](docs/22.md) | Keep scientific kernels independent of platform selection. |
| [23 · Migration protocol](docs/23.md) | Change one layer at a time and record the last passing configuration. |
| [24 · Troubleshooting a port](docs/24.md) | Locate the earliest failing operation before changing configuration. |
| [25 · Acceptance checklist](docs/25.md) | State exactly what passed, what failed and what remains untested. |
