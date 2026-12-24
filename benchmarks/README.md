# Timing protocol

The CSV files contain illustrative timings. From the root, run

```bash
hpc-scaling benchmarks/strong.csv --mode strong
hpc-scaling benchmarks/weak.csv --mode weak
```

Let $T_p$ be median elapsed seconds at worker count $p$ and $q$ the smallest count. Strong scaling holds total work fixed. Speedup is $T_q/T_p$ and efficiency is $qT_q/(pT_p)$. Weak scaling holds work per worker fixed and efficiency is $T_q/T_p$. The two files give 0.75 and about 0.909 respectively at eight workers.

For measured data, keep hardware type, precision, timing boundaries and algorithm fixed. Warm up, synchronize, measure the slowest rank and save one row per trial. Report variability separately. Use distinct files for different workloads and scaling protocols. A worker must represent the same unit throughout a file.
