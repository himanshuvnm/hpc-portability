# Further reading

- [Pennycook, Sewall and Lee, A Metric for Performance Portability](https://arxiv.org/abs/1611.07409) — basis for chapter 18.
- [Williams, Waterman and Patterson, Roofline](https://doi.org/10.1145/1498765.1498785) — arithmetic intensity and performance ceilings.
- [PyTorch distributed communication](https://docs.pytorch.org/docs/stable/distributed.html) and [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html) — backend support and process launch.
- [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html) — interpretation of the CUDA interface on AMD devices.
- [Slurm batch submission](https://slurm.schedmd.com/sbatch.html) and [OpenPBS](https://www.openpbs.org/) — scheduling terminology and syntax. Local instructions determine valid resource requests.
- [NumPy allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html) — compare its tolerance convention with chapter 3. The toolkit additionally rejects broadcasting and nonfinite values.
