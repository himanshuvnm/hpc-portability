"""Small, local probes and comparisons for scientific computing."""

from .metrics import compare, scaling_table
from .runtime import inspect_system, select_device, select_backend, preflight

__all__ = [
    "compare",
    "scaling_table",
    "inspect_system",
    "select_device",
    "select_backend",
    "preflight",
]
