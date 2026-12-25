"""Compare matched PyTorch float32 runs to NumPy and the discrete heat mode."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np
from examples.heat import solve
from hpc_portability import compare, inspect_system, preflight

LIMIT = 1e-5
GRIDS = (64, 128, 256)


def field_report(field, discrete, exact):
    if field.dtype != np.float32:
        raise ValueError("Expected float32 output")
    return dict(
        discrete=compare(discrete, field, atol=LIMIT, rtol=0),
        continuous_max_abs=(
            float(np.max(np.abs(field - exact))) if np.isfinite(field).all() else None
        ),
    )


def run(target):
    info = inspect_system()
    if not info["torch"]:
        raise RuntimeError(
            "Install PyTorch in this environment to run this comparison."
        )
    result = dict(
        environment=info,
        target=target,
        precision="float32",
        time=0.01,
        mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
        trials=[],
        status="pass",
    )
    available = target in info["devices"]
    if target == "mps" and available:
        with tempfile.TemporaryDirectory() as directory:
            check = preflight("mps", directory=directory)
            if not check["ok"]:
                raise RuntimeError("MPS preflight failed")
    for n in GRIDS:
        ref, discrete, exact = solve(n, "numpy", "float64")
        cpu, _, _ = solve(n, "cpu", "float32")
        entry = dict(
            cells=n,
            steps=(n * n + 24) // 25,
            numpy64_discrete_max_abs=float(np.max(np.abs(ref - discrete))),
            cpu=field_report(cpu, discrete, exact),
        )
        passed = (
            entry["numpy64_discrete_max_abs"] <= 1e-11
            and entry["cpu"]["discrete"]["ok"]
        )
        if target == "mps" and available:
            gpu, _, _ = solve(n, "mps", "float32")
            entry["mps"] = field_report(gpu, discrete, exact)
            entry["cpu_vs_mps"] = compare(cpu, gpu, atol=LIMIT, rtol=LIMIT)
            passed = (
                passed and entry["mps"]["discrete"]["ok"] and entry["cpu_vs_mps"]["ok"]
            )
        if not passed:
            result["status"] = "fail"
        result["trials"].append(entry)
    if not available and result["status"] == "pass":
        result["status"] = "unavailable"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["cpu", "mps"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # This process imports torch lazily. Do not enable generic MPS fallback.
    if args.target == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    try:
        report = run(args.target)
        payload = json.dumps(report, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf8") as f:
            f.write(payload + "\n")
    except (
        ValueError,
        RuntimeError,
        ArithmeticError,
        OSError,
        ImportError,
        AssertionError,
        TypeError,
    ) as exc:
        print(f"Verification error: {exc}", file=sys.stderr)
        return 2
    for trial in report["trials"]:
        row = f'{trial["cells"]:3} cells | CPU vs mode {trial["cpu"]["discrete"].get("max_abs")}'
        if "mps" in trial:
            row += f' | MPS vs mode {trial["mps"]["discrete"].get("max_abs")} | CPU vs MPS {trial["cpu_vs_mps"].get("max_abs")}'
        print(row)
    print(args.target, report["status"], args.output)
    return {"pass": 0, "fail": 1, "unavailable": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
