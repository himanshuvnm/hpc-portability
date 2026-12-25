# References

[Handbook](../PORTABILITY_MAP.md) · [Glossary](../TERMINOLOGY.md)

The linked chapters show where each source is used. For version-dependent behavior, match the documentation to the installed build. The definitions of acceptance and the migration checklist are working conventions for this handbook.

## Numerical analysis and verification

| Source | Chapters |
|---|---|
| [NumPy — allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html) | [03](03.md) |
| [Driscoll and Braun — Conditioning](https://fncbook.com/conditioning/) | [02](02.md), [03](03.md), [17](17.md) |
| [Driscoll and Braun — Absolute stability](https://fncbook.com/absstab-diffusion/) | [21](21.md) |
| [Driscoll and Braun — Finite differences](https://fncbook.com/finitediffs/) | [21](21.md) |
| [PyTorch — Numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) | [03](03.md), [17](17.md) |
| [NumPy — Data type promotion](https://numpy.org/doc/stable/reference/arrays.promotion.html) | [17](17.md) |
| [PyTorch — Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) | [02](02.md), [23](23.md), [25](25.md) |

## Performance and scaling

| Source | Chapters |
|---|---|
| [Pennycook, Sewall and Lee — A Metric for Performance Portability](https://arxiv.org/abs/1611.07409) | [01](01.md), [18](18.md), [23](23.md), [25](25.md) |
| [Williams, Waterman and Patterson — Roofline](https://doi.org/10.1145/1498765.1498785) | [20](20.md) |
| [NERSC — Roofline performance model](https://docs.nersc.gov/tools/performance/roofline/) | [18](18.md), [20](20.md) |
| [Cornell CAC — Scalability](https://www.cac.cornell.edu/education/training/stampedejan2015/scalability.pdf) | [01](01.md), [19](19.md) |
| [PyTorch — Benchmark utilities](https://docs.pytorch.org/docs/main/utils/benchmark.html) | [06](06.md), [19](19.md), [20](20.md) |
| [NVIDIA — CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) | [06](06.md), [07](07.md) |

## Hardware, software and deployment

| Source | Chapters |
|---|---|
| [Slurm — CPU management](https://slurm.schedmd.com/cpu_management.html) | [04](04.md) |
| [Slurm — Generic resources](https://slurm.schedmd.com/gres.html) | [05](05.md) |
| [Python — Virtual environments](https://docs.python.org/3/library/venv.html) | [08](08.md), [22](22.md) |
| [PyTorch — HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html) | [05](05.md), [09](09.md) |
| [PyTorch — MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html) | [09](09.md) |
| [PyTorch — Intel GPU support](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) | [05](05.md), [09](09.md), [22](22.md) |
| [Python Packaging Authority — Platform compatibility tags](https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/) | [08](08.md), [10](10.md) |
| [GCC — Dual ABI](https://gcc.gnu.org/onlinedocs/libstdc++/manual/using_dual_abi.html) | [10](10.md) |
| [Apptainer — GPU support](https://apptainer.org/docs/user/latest/gpu.html) | [11](11.md) |
| [Apptainer — Bind paths and mounts](https://apptainer.org/docs/user/latest/bind_paths_and_mounts.html) | [11](11.md) |

## Scheduling, communication and training

| Source | Chapters |
|---|---|
| [Slurm — sbatch](https://slurm.schedmd.com/sbatch.html) | [04](04.md), [12](12.md), [13](13.md) |
| [ALCF — Running jobs on Aurora](https://docs.alcf.anl.gov/aurora/running-jobs-aurora/) | [12](12.md) |
| [Slurm — Job accounting](https://slurm.schedmd.com/sacct.html) | [12](12.md), [24](24.md) |
| [PyTorch — torchrun](https://docs.pytorch.org/docs/main/elastic/run.html) | [13](13.md), [24](24.md) |
| [PyTorch — Distributed communication](https://docs.pytorch.org/docs/stable/distributed.html) | [07](07.md), [13](13.md), [14](14.md), [24](24.md) |
| [NVIDIA — NCCL collective operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) | [07](07.md), [14](14.md) |
| [PyTorch — DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) | [15](15.md) |
| [PyTorch — Fully sharded data parallelism](https://docs.pytorch.org/docs/main/distributed/fsdp.fully_shard.html) | [15](15.md) |
| [NERSC — I/O resources and best practices](https://docs.nersc.gov/performance/io/) | [16](16.md) |
| [PyTorch — Distributed checkpointing](https://docs.pytorch.org/docs/main/distributed/checkpoint.html) | [16](16.md) |
| [PyTorch — Saving and loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) | [16](16.md) |
