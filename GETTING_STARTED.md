# Running a controlled comparison

Follow the [README](README.md) for a clean NumPy environment. For development, install with `python -m pip install -e .` and run `make test smoke`. The core installation leaves PyTorch selection to the user or site.

## Change one factor

In a fresh working directory inside the installed checkout, use the commands below from the repository root. First run the NumPy reference. Install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) or use the supported site environment for the second run.

```bash
hpc-inspect
python examples/heat.py numpy64.npy
python examples/heat.py torch64.npy --engine cpu
hpc-validate numpy64.npy torch64.npy --atol 1e-12 --rtol 1e-12
```

For accelerator tests choose a device listed by hpc-inspect. Use float32 on both sides for this example. The tolerances illustrate a small, fixed problem and require reconsideration for new grids or claims.

```bash
target=cuda:0
hpc-preflight --device "$target" --directory .
python examples/heat.py host32.npy --precision float32
python examples/heat.py device32.npy --precision float32 --engine "$target"
hpc-validate host32.npy device32.npy --atol 1e-5 --rtol 1e-5
```

Replace the target with xpu:0 or mps as appropriate. Inspect the device report before interpreting timings. Preserve the command, software versions and solver parameters with the output.

## Distributed CPU check

On a host that permits local sockets and has a Gloo-enabled PyTorch build, run

```bash
hpc-backend --device cpu
torchrun --standalone --nproc-per-node=2 examples/collective.py
```

The expected rank-zero message is `2 ranks, sum = 3`. A backend recommendation only verifies build support. See [validation](validation/README.md) for the current test boundary.
