# Glossary

[Handbook](PORTABILITY_MAP.md) · [Toolkit](docs/tools.md) · [References](docs/references.md)

Select a term to see it in context.

## A–D

| Term | Meaning in this handbook |
|---|---|
| [ABI](docs/10.md) | Application binary interface. Rules for exchanging compiled data and calling functions across binary boundaries. |
| [Absolute tolerance](docs/03.md) | Allowed difference in field units when the reference value is zero. |
| [Accelerator](docs/05.md) | Processor specialized for work such as parallel array operations. |
| [Affinity](docs/04.md) | Restriction or preference governing placement on hardware resources. |
| [All-gather](docs/14.md) | Collective that delivers contributions from every rank to each participant. |
| [All-reduce](docs/14.md) | Collective that combines inputs and returns the reduced value to every participant. |
| [Allocation](docs/12.md) | Resources granted to a job for a defined time. |
| [API](docs/10.md) | Application programming interface. The calls, types and behavior a library exposes to its users. |
| [Arithmetic intensity](docs/20.md) | Floating-point operations per byte transferred across a specified memory boundary. |
| [Backend](docs/14.md) | Implementation providing a service, here communication among workers. |
| [Backward error](docs/17.md) | Size of an input perturbation that would make a computed answer exact. |
| [Bandwidth](docs/07.md) | Data transferred per unit time across a specified interface. |
| [Bind mount](docs/11.md) | Host directory or file made accessible at a specified container path. |
| [Checkpoint](docs/16.md) | Saved state for restarting a computation. Its required contents depend on the intended restart. |
| [Collective](docs/14.md) | Group operation such as summing values across ranks. |
| [Conditioning](docs/17.md) | Sensitivity of a problem's output to perturbations of its inputs. |
| [Container](docs/11.md) | Packaged userspace environment that uses host services such as the kernel. |
| [CPU](docs/04.md) | Central processing unit. A scheduler may use CPU to denote a core or a hardware thread. |
| [CUDA](docs/09.md) | NVIDIA computing platform. PyTorch also uses the cuda interface on ROCm builds. |
| [Data-parallel degree](docs/15.md) | Number of replicas processing distinct portions of a batch. |
| [DDP](docs/15.md) | DistributedDataParallel, the PyTorch module wrapper that synchronizes gradients across replicas. |
| [Device ordinal](docs/05.md) | Index in a process's visible list of a device type. |
| [Device visibility](docs/05.md) | Set and ordering of devices accessible to a particular process. |
| [Discretization error](docs/21.md) | Difference between the exact continuous solution sampled on the grid and the exact solution of the discrete equations. |
| [Distributed data parallelism](docs/15.md) | Training with replicated models, separate samples and synchronized gradients. |

## E–L

| Term | Meaning in this handbook |
|---|---|
| [Efficiency](docs/19.md) | Achieved scaling relative to an explicitly defined ideal and baseline. |
| [Environment](docs/08.md) | Active software builds, libraries, drivers and settings. |
| [Forward error](docs/17.md) | Difference between a computed answer and the exact answer for the given input. |
| [FSDP](docs/15.md) | Fully sharded data parallelism. Model state is partitioned among participating ranks. |
| [FTCS](docs/21.md) | Forward time, centered space. The example combines forward Euler with a centered second difference. |
| [Global batch](docs/15.md) | Total number of samples contributing to one optimizer update. |
| [Gloo](docs/14.md) | Communication library commonly used for CPU collectives. |
| [GPU](docs/05.md) | Graphics processing unit used here for parallel computation. |
| [Gradient accumulation](docs/15.md) | Combining contributions from multiple microbatches before an optimizer step. |
| [HIP](docs/09.md) | Portable GPU programming interface used in the ROCm ecosystem. |
| [Image digest](docs/11.md) | Content identifier for a specific container image or manifest. |
| [Interconnect](docs/07.md) | Hardware connecting processors, devices or nodes for data exchange. |
| [Latency](docs/07.md) | Elapsed time associated with initiating and completing an operation, often estimated at small message sizes. |
| [Launcher](docs/13.md) | Program that creates the workers in a job step. |
| [Local rank](docs/13.md) | Worker index within one host for a launch. |

## M–R

| Term | Meaning in this handbook |
|---|---|
| [Microbatch](docs/15.md) | A local group of examples processed together in one forward and backward pass. |
| [MPI](docs/11.md) | Message Passing Interface standard for process communication. |
| [MPS](docs/09.md) | Metal Performance Shaders, the Apple acceleration path discussed here. |
| [NCCL](docs/14.md) | NVIDIA Collective Communications Library. |
| [Node](docs/04.md) | A compute host whose resources may be allocated wholly or in part. |
| [NUMA](docs/04.md) | Nonuniform memory access, where access cost depends on placement. |
| [Observable](docs/02.md) | A selected quantity derived from a solution, such as a weighted mean or peak location. |
| [PBS](docs/12.md) | Portable Batch System family of workload managers. |
| [Performance portability](docs/18.md) | Efficiency across a declared platform set with a common correctness condition and stated normalization. |
| [Physical measure](docs/02.md) | Weight assigned to parts of a domain, such as cell area or volume. |
| [Portability](docs/01.md) | Ability to run a specified workload on declared targets under explicit acceptance criteria. |
| [Process group](docs/14.md) | Collection of workers that participate in a given set of communication operations. |
| [Rank](docs/13.md) | Worker identifier within a process group. |
| [RCCL](docs/09.md) | AMD ROCm Communication Collectives Library for collective and point-to-point communication. |
| [Reduce-scatter](docs/14.md) | Collective that combines contributions and distributes partitions of the result. |
| [Relative tolerance](docs/03.md) | Dimensionless multiplier applied to the absolute reference value. |
| [Rendezvous](docs/13.md) | Coordination through which workers establish group membership for a launch. |
| [Reproducibility](docs/01.md) | Extent to which rerunning a documented procedure recovers the stated results under specified conditions. |
| [RMSE](docs/03.md) | Root mean squared error. Square root of the mean squared difference over corresponding entries. |
| [ROCm](docs/09.md) | AMD GPU computing software stack. |
| [Roofline](docs/20.md) | Model bounding operation rate using arithmetic intensity, bandwidth and compute throughput. |
| [Roundoff](docs/17.md) | Error introduced by representing or computing a value at finite precision. |
| [Runtime](docs/09.md) | Software supporting execution of compiled or interpreted operations. |

## S–Z

| Term | Meaning in this handbook |
|---|---|
| [Scalability](docs/01.md) | How a workload's cost or throughput changes as resources and problem size vary. |
| [Scheduler](docs/12.md) | System that decides when and where jobs run. |
| [Shard](docs/16.md) | A partition of state or data, such as a subset of model parameters stored by one rank. |
| [Slurm](docs/12.md) | Cluster workload manager supporting resource allocations and job steps. |
| [Speedup](docs/19.md) | Baseline time divided by target time for a fixed amount of work. |
| [Strong scaling](docs/19.md) | Vary worker count at fixed total work. |
| [Synchronization](docs/20.md) | Coordination that establishes completion or ordering among operations or workers. |
| [Throughput](docs/20.md) | Useful work completed per unit time, with the work unit and timing boundary stated. |
| [Wall time](docs/19.md) | Elapsed real time between chosen start and stop events. |
| [Warm-up](docs/20.md) | Preliminary operations used to separate startup effects from steady-state measurements. |
| [Weak scaling](docs/19.md) | Vary worker count at fixed work per worker. |
| [Wheel](docs/10.md) | Python package distribution archive with tags identifying compatible environments. |
| [World size](docs/13.md) | Number of workers in the distributed group under discussion. |
| [XCCL](docs/14.md) | PyTorch collective backend for Intel XPU devices. |
| [XPU](docs/09.md) | PyTorch device interface for Intel GPUs. |
