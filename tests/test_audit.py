"""Regressions for public functions, console entry points."""

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch
import numpy as np
import hpc_portability as h
from hpc_portability import cli


class Reports(unittest.TestCase):
    def test_first_failure_is_not_largest_error(self):
        report = h.compare(
            np.array([[0.0, 100.0]]), np.array([[2e-6, 100.0008]]), atol=1e-6, rtol=1e-5
        )
        self.assertEqual(report["first_failed_index"], [0, 0])
        self.assertEqual(report["worst_index"], [0, 1])
        self.assertEqual(report["mismatches"], 1)

    def test_scalar_failure(self):
        self.assertEqual(h.compare(0.0, 1.0, atol=0, rtol=0)["first_failed_index"], [])

    def test_serializable(self):
        r = h.compare(
            np.ones(1, dtype="float16"),
            np.ones(1, dtype="float32"),
            atol=np.float32(0),
            rtol=0,
        )
        self.assertIsNone(r["first_failed_index"])
        self.assertEqual(r["candidate_dtype"], "float32")
        json.dumps(r, allow_nan=False)

    def test_bad_tolerances(self):
        for x in [True, np.inf, np.nan, -1.0]:
            with self.assertRaises(ValueError):
                h.compare([1.0], [1.0], atol=x, rtol=0)

    def test_nan_report(self):
        r = h.compare([np.nan, 2.0], [1.0, 2.0], atol=0, rtol=0)
        self.assertEqual(r["reference_nonfinite"], 1)
        self.assertFalse(r["ok"])
        json.dumps(r, allow_nan=False)

    def test_repeat_range(self):
        r = h.scaling_table([(2, 8), (2, 6), (4, 4)])[0]
        self.assertEqual((r["min_seconds"], r["seconds"], r["max_seconds"]), (6, 7, 8))

    def test_median_of_large_times(self):
        r = h.scaling_table([(2, 1e308), (2, 1e308), (4, 5e307)])
        self.assertEqual(r[-1]["speedup"], 2)

    def test_unrepresentable_ratio(self):
        with self.assertRaises(ValueError):
            h.scaling_table([(2, 1e308), (4, 1e-308)])

    def test_bool_seconds(self):
        with self.assertRaises(ValueError):
            h.scaling_table([(2, True), (4, 1)])


class LocalProbes(unittest.TestCase):
    def test_numpy_only(self):
        with patch("hpc_portability.runtime._torch", return_value=None):
            r = h.inspect_system()
            self.assertEqual(r["devices"], ["cpu"])
            self.assertIsNone(r["mps_built"])

    def test_no_secret_values(self):
        with (
            patch("hpc_portability.runtime._torch", return_value=None),
            patch.dict(os.environ, {"SLURM_JOB_ID": "hidden-value"}),
        ):
            r = h.inspect_system()
            self.assertIn("Slurm", r["schedulers"])
            self.assertNotIn("hidden-value", json.dumps(r))

    def test_auto_selection(self):
        info = {"devices": ["cpu", "mps", "xpu:0", "cuda:0"]}
        self.assertEqual(h.select_device(info=info), "cuda:0")

    def test_invalid_rank(self):
        for rank in [-1, True, 1.2]:
            with self.assertRaises(ValueError):
                h.select_device("cpu", local_rank=rank, info={"devices": ["cpu"]})

    def test_no_fabricated_backend(self):
        with self.assertRaises(ValueError):
            h.select_backend(
                "mps", info={"devices": ["cpu", "mps"], "backends": ["gloo"]}
            )

    def test_distributed_is_local(self):
        with patch(
            "hpc_portability.runtime.inspect_system",
            return_value=dict(devices=["cpu"], backends=["gloo"]),
        ):
            r = h.preflight("cpu", distributed=True)
            self.assertFalse(r["collective_tested"])
            self.assertTrue(r["capacity_ok"])

    def test_missing_directory(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("hpc_portability.runtime._torch", return_value=None),
        ):
            with self.assertRaises(ValueError):
                h.preflight(directory=Path(d) / "missing")

    def test_invalid_capacity(self):
        with patch("hpc_portability.runtime._torch", return_value=None):
            with self.assertRaises(ValueError):
                h.preflight(min_bytes=np.nan)


class Commands(unittest.TestCase):
    def call_cli(self, command, *args):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", ["hpc-" + command, *args]),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = getattr(cli, command)()
        return code, json.loads(err.getvalue() if code == 2 else out.getvalue())

    def test_all_six(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "hpc_portability.runtime.inspect_system",
                return_value=dict(devices=["cpu"], backends=["gloo"]),
            ),
        ):
            path = Path(folder) / "a.npy"
            np.save(path, [2.0])
            for cmd, args in dict(
                inspect=[],
                device=[],
                backend=[],
                preflight=["--directory", folder],
                validate=[str(path), str(path), "--atol", "0", "--rtol", "0"],
                scaling=["benchmarks/weak.csv", "--mode", "weak"],
            ).items():
                with self.subTest(cmd=cmd):
                    self.assertEqual(self.call_cli(cmd, *args)[0], 0)

    def test_npz_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p = str(Path(folder) / "a.npz")
            np.savez(p, x=[0.0])
            code, r = self.call_cli("validate", p, p, "--rtol", "0", "--atol", "0")
            self.assertEqual(code, 2)
            self.assertIn(".npy", r["error"])

    def test_csv_bom(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("workers,seconds\n1,2\n2,1\n", encoding="utf-8-sig")
            self.assertEqual(self.call_cli("scaling", str(p), "--mode", "strong")[0], 0)

    def test_csv_incomplete(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("workers,seconds\n1,2\n2\n")
            code, r = self.call_cli("scaling", str(p), "--mode", "weak")
            self.assertEqual(code, 2)
            self.assertIn("line 3", r["error"])


class HeatDriver(unittest.TestCase):
    """Exercise report logic with explicit synthetic device records."""

    def simulate(self, visible, delta=0):
        from scripts import verify_heat as driver

        def solve(n, engine, precision):
            a = np.zeros(n)
            return (a + (delta if engine == "mps" else 0)).astype(precision), a, a

        info = {"devices": visible, "torch": "simulated"}
        with (
            patch.object(driver, "inspect_system", return_value=info),
            patch.object(driver, "solve", side_effect=solve),
            patch.object(driver, "preflight", return_value={"ok": True}),
        ):
            return driver.run("mps")

    def test_missing_device_stays_unavailable(self):
        r = self.simulate(["cpu"])
        self.assertEqual(r["status"], "unavailable")
        self.assertNotIn("cpu_vs_mps", r["trials"][0])

    def test_detects_device_mismatch(self):
        r = self.simulate(["cpu", "mps"], delta=0.01)
        self.assertEqual(r["status"], "fail")
        self.assertFalse(r["trials"][0]["cpu_vs_mps"]["ok"])

    def test_matched_fields(self):
        r = self.simulate(["cpu", "mps"])
        self.assertEqual(r["status"], "pass")
        self.assertEqual(len(r["trials"]), 3)

    def test_nonfinite(self):
        from scripts.verify_heat import field_report

        r = field_report(np.array([np.nan], dtype=np.float32), np.zeros(1), np.zeros(1))
        self.assertFalse(r["discrete"]["ok"])
        self.assertIsNone(r["continuous_max_abs"])
