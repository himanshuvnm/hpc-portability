"""Local checks only. Never initialize a distributed process group."""

import os, platform, shutil, tempfile
from pathlib import Path
import numpy as np


def _torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return None
    return torch


def inspect_system():
    """Report visible devices and build features without dumping environment variables."""
    torch = _torch()
    devices = ["cpu"]
    backends = []
    mps_built = None
    if torch is not None:
        for kind in ("cuda", "xpu"):
            api = getattr(torch, kind, None)
            if api and api.is_available():
                devices.extend(f"{kind}:{i}" for i in range(api.device_count()))
        mps = getattr(torch.backends, "mps", None)
        mps_built = bool(mps and mps.is_built())
        if mps_built and mps.is_available():
            devices.append("mps")
        dist = getattr(torch, "distributed", None)
        if dist and dist.is_available():
            backends = [
                b
                for b in ("gloo", "nccl", "xccl", "mpi")
                if getattr(dist, f"is_{b}_available", lambda: False)()
            ]
    return dict(
        os=platform.system(),
        arch=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__) if torch else None,
        hip=getattr(torch.version, "hip", None) if torch else None,
        mps_built=mps_built,
        devices=devices,
        backends=backends,
        schedulers=[
            s
            for s, k in [("Slurm", "SLURM_JOB_ID"), ("PBS", "PBS_JOBID")]
            if k in os.environ
        ],
    )


def select_device(request="auto", *, local_rank=None, info=None):
    """Select by visible ordinal. Never wrap an invalid rank."""
    if local_rank is not None and (type(local_rank) is not int or local_rank < 0):
        raise ValueError("Local rank must be a nonnegative integer")
    if info is None:
        info = inspect_system()
    devices = info.get("devices")
    if (
        not isinstance(devices, (list, tuple))
        or not devices
        or not all(isinstance(d, str) for d in devices)
    ):
        raise ValueError("Expected a nonempty device list")

    if request == "auto":
        request = next(
            (
                k
                for k in ("cuda", "xpu", "mps")
                if any(d.split(":")[0] == k for d in devices)
            ),
            "cpu",
        )
    if request in ("cuda", "xpu"):
        request = f"{request}:{0 if local_rank is None else local_rank}"
    if request not in devices:
        raise ValueError(f"{request} unavailable. Visible devices: {devices}")
    return request


def select_backend(device, *, info=None):
    """Recommend a compiled PyTorch backend for the selected device family."""
    if info is None:
        info = inspect_system()
    kind = select_device(device, info=info).split(":")[0]
    name = {"cuda": "nccl", "cpu": "gloo", "xpu": "xccl"}.get(kind)
    if name is None or name not in info.get("backends", []):
        raise ValueError(f"No recommended PyTorch backend available for {kind}")
    return name


def preflight(
    request="auto", *, directory=".", min_bytes=0, distributed=False, local_rank=None
):
    """Probe an existing output directory and run one local matrix product."""
    info = inspect_system()
    device = select_device(request, local_rank=local_rank, info=info)
    backend = select_backend(device, info=info) if distributed else None
    if type(min_bytes) is not int or min_bytes < 0:
        raise ValueError("Minimum bytes must be a nonnegative integer")
    if not Path(directory).is_dir():
        raise ValueError("Preflight needs an existing output directory")
    with tempfile.NamedTemporaryFile(dir=Path(directory)) as probe:
        probe.write(b"ok")
        probe.flush()
        os.fsync(probe.fileno())
    free = shutil.disk_usage(directory).free
    x = np.array([[1, 2], [3, 4]], dtype=np.float32)
    if device == "cpu":
        y = x @ x
    else:
        z = _torch().as_tensor(x, device=device)
        y = (z @ z).cpu().numpy()
    passed = bool(np.array_equal(y, [[7, 10], [15, 22]]))
    return dict(
        ok=passed and free >= min_bytes,
        device=device,
        backend=backend,
        write=True,
        capacity_ok=free >= min_bytes,
        collective_tested=False,
        engine="numpy" if device == "cpu" else "torch",
        free_bytes=free,
        min_bytes=min_bytes,
        matmul=passed,
    )
