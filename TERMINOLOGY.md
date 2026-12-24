# Glossary

[Handbook](PORTABILITY_MAP.md) · [Software](docs/tools.md)

| Term | Operational meaning |
|---|---|
| Accelerator | Processor specialized for work such as parallel array operations. |
| Affinity | Restriction or preference governing placement on hardware resources. |
| Allocation | Resources granted to a job for a defined time. |
| ABI | Binary interface governing how compiled components interoperate. |
| API | Documented interface used by application code. |
| Backend | Implementation providing a service, here communication among workers. |
| Collective | Group operation such as summing values across ranks. |
| CUDA | NVIDIA computing platform. PyTorch also uses the cuda interface on ROCm builds. |
| Device ordinal | Index in a process's visible list of a device type. |
| Distributed data parallelism | Training with replicated models, separate samples and synchronized gradients. |
| Environment | Active software builds, libraries, drivers and settings. |
| Gloo | Communication library commonly used for CPU collectives. |
| GPU | Graphics processing unit used here for parallel computation. |
| HIP | Portable GPU programming interface used in the ROCm ecosystem. |
| Launcher | Program that creates the workers in a job step. |
| Local rank | Worker index within one host for a launch. |
| MPI | Message Passing Interface standard for process communication. |
| MPS | Metal Performance Shaders, the Apple acceleration path discussed here. |
| NCCL | NVIDIA Collective Communications Library. |
| Node | A compute host whose resources may be allocated wholly or in part. |
| NUMA | Nonuniform memory access, where access cost depends on placement. |
| PBS | Portable Batch System family of workload managers. |
| Rank | Worker identifier within a process group. |
| ROCm | AMD GPU computing software stack. |
| Runtime | Software supporting execution of compiled or interpreted operations. |
| Scheduler | System that decides when and where jobs run. |
| Slurm | Cluster workload manager supporting resource allocations and job steps. |
| Strong scaling | Vary worker count at fixed total work. |
| Weak scaling | Vary worker count at fixed work per worker. |
| World size | Number of workers in the distributed group under discussion. |
| XCCL | PyTorch collective backend for Intel XPU devices. |
| XPU | PyTorch device interface for Intel GPUs. |
