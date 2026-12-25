"""Capture a local probe, compare two snapshots or render a saved audit."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from .heat import solve
from .metrics import compare
from .runtime import inspect_system, preflight, select_backend

SCHEMA = "hpc-portability/audit-1"
ENV = ("os", "arch", "python", "numpy", "torch", "hip", "mps_built",
       "devices", "backends", "schedulers")


def capture(device="auto", directory=".", min_bytes=0):
    env = inspect_system()
    probe = preflight(device, directory=directory, min_bytes=min_bytes)
    try:
        probe["backend"] = select_backend(probe["device"], info=env)
    except ValueError:
        pass  # A local check does not require a collective backend.
    engine = "numpy" if probe["device"] == "cpu" else probe["device"]
    field, discrete, exact = solve(64, engine, "float32")
    heat = compare(discrete, field, atol=1e-5, rtol=0)
    heat["continuous_max_abs"] = compare(exact, field, atol=0, rtol=0).get("max_abs")
    return dict(schema=SCHEMA, utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                environment=env, probe=probe, heat=heat, ok=probe["ok"] and heat["ok"])


def load(path):
    data = Path(path).read_text(encoding="utf-8")
    d = json.loads(data)
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise ValueError("Expected a version 1 hpc-audit snapshot")
    env, p, h = d["environment"], d["probe"], d["heat"]
    for key in ENV:
        value = env[key]
        if key in ("devices", "backends", "schedulers"):
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError("Invalid inventory")
    flags = [p["write"], p["capacity_ok"], p["matmul"], p["ok"], h["ok"], d["ok"]]
    if (any(type(x) is not bool for x in flags) or p["ok"] != all(flags[:3])
            or d["ok"] != (p["ok"] and h["ok"]) or p["collective_tested"] is not False
            or h["shape"] != [64] or h["atol"] != 1e-5 or h["rtol"] != 0
            or h["candidate_dtype"] != "float32" or p["device"] not in env["devices"]
            or p["capacity_ok"] != (p["free_bytes"] >= p["min_bytes"])):
        raise ValueError("Inconsistent audit data")
    if h["ok"] and not (0 <= h["max_abs"] <= h["atol"]):
        raise ValueError("Inconsistent numerical result")
    json.dumps(d, allow_nan=False)
    return d


def differences(a, b):
    changes = {}
    for section, fields in (("environment", ENV),
                            ("probe", ("device", "engine", "backend", "min_bytes",
                                       "capacity_ok", "matmul", "write")), ("heat", ("ok",))):
        for key in fields:
            x, y = a[section][key], b[section][key]
            if x != y:
                changes[f"{section}.{key}"] = {"source": x, "target": y}
    src, dst = a["environment"], b["environment"]
    notes = []
    if a["probe"]["device"] not in dst["devices"]:
        notes.append("Source device ordinal or family is absent. Review device mapping.")
    if set(src["backends"]) - set(dst["backends"]):
        notes.append("Backend availability changed. Verify the intended collective on target.")
    if any(src[k] != dst[k] for k in ("arch", "python", "numpy", "torch", "hip")):
        notes.append("Check binary compatibility and repeat workload validation.")
    if not (a["ok"] and b["ok"]):
        notes.append("Resolve failed local checks before interpreting a migration.")
    return dict(changes=changes, source_ok=a["ok"], target_ok=b["ok"], review=notes,
                scope="Inventory and local checks only. Field equivalence is untested.")


def run(action):
    parser = argparse.ArgumentParser(prog="hpc-" + action)
    if action == "audit":
        parser.add_argument("--device", default="auto")
        parser.add_argument("--directory", default=".")
        parser.add_argument("--min-bytes", type=int, default=0)
    else:
        parser.add_argument("source")
        if action == "diff":
            parser.add_argument("target")
    parser.add_argument("--output", type=Path, help="New file (default stdout)")
    args = parser.parse_args()
    try:
        if action == "audit":
            data = capture(args.device, args.directory, args.min_bytes)
        elif action == "diff":
            data = differences(load(args.source), load(args.target))
        else:
            from .report import render
            data = render(load(args.source))
        text = data if isinstance(data, str) else json.dumps(data, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as out:
                print(text, file=out)
        else:
            print(text)
        return int(action == "audit" and not data["ok"])
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, ArithmeticError,
            ImportError, AttributeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 2


def audit():
    return run("audit")


def diff():
    return run("diff")


def report():
    return run("report")
