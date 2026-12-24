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
    if torch is not None:
        for kind in ("cuda", "xpu"):
            api = getattr(torch, kind, None)
            if api and api.is_available():
                devices.extend(f"{kind}:{i}" for i in range(api.device_count()))
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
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
    devices = (info or inspect_system())["devices"]
    if request == "auto":
        request = next((d.split(":")[0] for d in devices if d != "cpu"), "cpu")
    if request in ("cuda", "xpu"):
        request = f"{request}:{0 if local_rank is None else local_rank}"
    if request not in devices:
        raise ValueError(f"{request} unavailable. Visible devices: {devices}")
    return request


def select_backend(device, *, info=None):
    """Recommend a compiled PyTorch backend for the selected device family."""
    info = info or inspect_system()
    kind = select_device(device, info=info).split(":")[0]
    name = {"cuda": "nccl", "cpu": "gloo", "xpu": "xccl"}.get(kind)
    if name not in info["backends"]:
        raise ValueError(f"No recommended PyTorch backend available for {kind}")
    return name


def preflight(
    request="auto", *, directory=".", min_bytes=0, distributed=False, local_rank=None
):
    """Probe an existing output directory and run one local matrix product."""
    info = inspect_system()
    device = select_device(request, local_rank=local_rank, info=info)
    backend = select_backend(device, info=info) if distributed else None
    if min_bytes < 0:
        raise ValueError("Minimum bytes must be nonnegative")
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
        free_bytes=free,
        min_bytes=min_bytes,
        matmul=passed,
    )
