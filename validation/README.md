# Verification against a discrete mode and an exact solution

Consider $u_t=u_{xx}$ on the periodic unit interval with $u(x,0)=\sin(2\pi x)$. At time $T=0.01$ the solution is $e^{-4\pi^2 T}\sin(2\pi x)$. Set $h=1/N$, $M=\lceil N^2/25\rceil$ and $r=T/(Mh^2)$. The explicit step is

$$
u_j^{k+1}=u_j^k+r(u_{j-1}^k-2u_j^k+u_{j+1}^k).
$$

Indices wrap periodically. Since $r\leq 1/4$, each update is a convex combination. A unit-frequency sine is an eigenvector of the update with eigenvalue $1-4r\sin^2(\pi/N)$. Raising that factor to $M$ gives the exact discrete amplitude in real arithmetic. The discrepancy from the continuous solution includes time and space discretization. With this schedule $\Delta t=O(h^2)$, so both contributions are of order $h^2$ or smaller for smooth data.

## Reproduce the table

```bash
for n in 64 128 256; do
    python examples/heat.py "grid-$n.npy" --cells "$n"
done
```

[Table](../README.md) measured on Linux x86-64, Python 3.12.16, NumPy 2.3.5, float64. The separate 128-cell PyTorch CPU comparison used 2.16.0+cpu. Maximum inter-engine difference was zero in this run. Exact equality is not a portability requirement.

## Evidence boundaries

- The [tests](../tests/test_portability.py) use a discrete-mode maximum error below 1e-11 and successive continuous-error ratios within 0.05 of four on these grids.
- Gloo was reported available. Two local workers encountered an operating-system permission error creating the Gloo TCP transport. Successful multi-process execution remains unverified.
- See the separate [Apple Silicon comparison](heat-audit.md#apple-silicon) for single-process MPS results. Cluster runs remain unverified. The timing CSV files are synthetic.
