"""Console adapters. Emit a single JSON document per invocation."""

import argparse, csv, json, sys
import numpy as np
from . import runtime, metrics


def _field(path):
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.ndarray):
        data.close()
        raise ValueError("Expected a single .npy array, not a .npz archive")
    return data


def _run(command):
    p = argparse.ArgumentParser(prog="hpc-" + command)
    if command in ("device", "backend", "preflight"):
        p.add_argument(
            "--device",
            default="auto",
            help="auto, cpu, cuda, xpu, mps or an indexed GPU",
        )
        p.add_argument(
            "--local-rank", type=int, help="visible ordinal for unindexed cuda or xpu"
        )
    if command == "preflight":
        p.add_argument("--directory", default=".")
        p.add_argument("--min-bytes", type=int, default=0)
        p.add_argument(
            "--distributed",
            action="store_true",
            help="require a compiled backend without launching ranks",
        )
    if command == "validate":
        p.add_argument("reference")
        p.add_argument("candidate")
        for arg in ("atol", "rtol"):
            p.add_argument("--" + arg, type=float, required=True)
    if command == "scaling":
        p.add_argument("csv")
        p.add_argument("--mode", choices=["strong", "weak"], required=True)
    a = p.parse_args()
    try:
        if command == "inspect":
            result = runtime.inspect_system()
        elif command == "preflight":
            result = runtime.preflight(
                a.device,
                directory=a.directory,
                min_bytes=a.min_bytes,
                distributed=a.distributed,
                local_rank=a.local_rank,
            )
        elif command in ("device", "backend"):
            info = runtime.inspect_system()
            selected = runtime.select_device(
                a.device, local_rank=a.local_rank, info=info
            )
            result = dict(device=selected)
            if command == "backend":
                result.update(backend=runtime.select_backend(selected, info=info))
        elif command == "validate":
            result = metrics.compare(
                _field(a.reference),
                _field(a.candidate),
                atol=a.atol,
                rtol=a.rtol,
            )
        else:
            with open(a.csv, newline="", encoding="utf-8-sig") as f:
                rows = csv.DictReader(f, strict=True)
                if rows.fieldnames != ["workers", "seconds"]:
                    raise ValueError("Expected CSV header workers,seconds")
                pairs = []
                for r in rows:
                    try:
                        if None in r:
                            raise ValueError("Unexpected extra column")
                        pairs.append((int(r["workers"]), float(r["seconds"])))
                    except (ValueError, TypeError) as exc:
                        raise ValueError(
                            f"Invalid timing row at line {rows.line_num}"
                        ) from exc
                result = dict(mode=a.mode, rows=metrics.scaling_table(pairs, a.mode))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result.get("ok", True) else 1
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        ArithmeticError,
        TypeError,
        EOFError,
        csv.Error,
    ) as e:
        print(json.dumps(dict(error=str(e))), file=sys.stderr)
        return 2


def inspect():
    return _run("inspect")


def device():
    return _run("device")


def backend():
    return _run("backend")


def preflight():
    return _run("preflight")


def scaling():
    return _run("scaling")


def validate():
    return _run("validate")
