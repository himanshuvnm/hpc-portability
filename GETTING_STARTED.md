# Running a controlled comparison

Follow the [README](README.md) for a clean NumPy environment. For development, install with `python -m pip install -e .` and run `make test smoke`. The core installation leaves PyTorch selection to the user or site.

## Compare frameworks on the CPU

Install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) in the active environment or use the site installation. From the repository root, run the same 128-cell problem in float64 with NumPy and PyTorch.

```bash
trial=$(mktemp -d)
hpc-inspect
python examples/heat.py "$trial/numpy64.npy"
python examples/heat.py "$trial/torch64.npy" --engine cpu
hpc-validate "$trial/numpy64.npy" "$trial/torch64.npy" --atol 1e-12 --rtol 1e-12
```

## Compare devices in PyTorch

Choose a device reported by `hpc-inspect`. Replace `cuda:0` with `xpu:0` or `mps` as appropriate. Hold the grid, framework and precision fixed while changing the device.

```bash
trial=$(mktemp -d)
target=cuda:0
hpc-preflight --device "$target" --directory "$trial" &&
python examples/heat.py "$trial/host32.npy" --precision float32 --engine cpu &&
python examples/heat.py "$trial/device32.npy" --precision float32 --engine "$target" &&
hpc-validate "$trial/host32.npy" "$trial/device32.npy" --atol 1e-5 --rtol 1e-5
```

These tolerances apply to the example. Reconsider them when changing the problem or precision. Save the commands, software versions and solver settings with the outputs. To repeat the three-grid Apple Silicon comparison with fallback disabled, follow the [validation procedure](validation/heat-audit.md#repeat-in-an-installed-pytorch-environment).

## Distributed CPU check

On a host that permits local sockets and has a Gloo-enabled PyTorch build, run

```bash
hpc-backend --device cpu
torchrun --standalone --nproc-per-node=2 examples/collective.py
```

The expected rank-zero message is `2 ranks, sum = 3`. A backend recommendation only verifies build support. See [validation](validation/README.md) for the current test boundary.
