import io, json, unittest, tempfile
from unittest.mock import patch
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import numpy as np
import hpc_portability as h
from hpc_portability import cli
from examples.heat import solve


class Tests(unittest.TestCase):
    def check(self, x, y, atol=0, rtol=0):
        return h.compare(
            np.asarray(x, float), np.asarray(y, float), atol=atol, rtol=rtol
        )

    def test_tolerance(self):
        self.assertTrue(self.check([0, 100], [0.01, 101], 0.01, 0.01)["ok"])
        self.assertFalse(self.check([0], [0.01], 0, 1)["ok"])

    def test_shape(self):
        with self.assertRaises(ValueError):
            self.check([1], [[1]])

    def test_empty(self):
        with self.assertRaises(ValueError):
            self.check([], [])

    def test_nonfinite(self):
        for x in [np.inf, np.nan]:
            self.assertFalse(self.check([x], [x])["ok"])

    def test_negative(self):
        with self.assertRaises(ValueError):
            self.check([0], [0], -1)

    def test_zero(self):
        self.assertIsNone(self.check([0], [0])["relative_l2"])

    def test_norm(self):
        self.assertAlmostEqual(self.check([3, 4], [3, 5])["relative_l2"], 0.2)

    def test_large(self):
        self.assertAlmostEqual(self.check([1e220], [2e220])["relative_l2"], 1.0)

    def test_type(self):
        with self.assertRaises(ValueError):
            h.compare([1], [1], atol=0, rtol=0)

    def test_strong(self):
        x = h.scaling_table([(8, 20), (2, 61), (2, 59)])[-1]
        self.assertEqual(x["efficiency"], 0.75)
        self.assertEqual(x["speedup"], 3)

    def test_weak(self):
        x = h.scaling_table([(1, 10), (2, 12)], "weak")[-1]
        self.assertAlmostEqual(x["efficiency"], 10 / 12)
        self.assertNotIn("speedup", x)

    def test_bad_trials(self):
        for pair in [(0, 10), (1, -1), (1, np.nan), (2, 0), (2, 1)]:
            with self.assertRaises(ValueError):
                h.scaling_table([(2, 10), pair])

    def test_backend(self):
        for kind, b in [("cuda", "nccl"), ("xpu", "xccl")]:
            info = dict(devices=["cpu", kind + ":0"], backends=[b])
            self.assertEqual(h.select_backend("auto", info=info), b)
            with self.assertRaises(ValueError):
                h.select_device(kind, local_rank=1, info=info)

    def test_cpu(self):
        info = dict(devices=["cpu"], backends=[])
        with self.assertRaises(ValueError):
            h.select_device("cuda", info=info)
        with self.assertRaises(ValueError):
            h.select_backend("cpu", info=info)

    def test_disk(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("hpc_portability.runtime._torch", return_value=None),
        ):
            self.assertTrue(h.preflight(directory=d)["ok"])
            self.assertFalse(h.preflight(directory=d, min_bytes=10**25)["ok"])
            self.assertFalse(list(Path(d).iterdir()))

    def test_convergence(self):
        errors = []
        for n in (64, 128, 256):
            u, d, e = solve(n)
            self.assertLess(max(abs(u - d)), 1e-11)
            errors.append(max(abs(u - e)))
        for a, b in zip(errors, errors[1:]):
            self.assertAlmostEqual(a / b, 4, delta=0.05)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = [str(Path(d) / s) for s in ("a.npy", "b.npy")]
            np.save(a, [1.0])
            np.save(b, [2.0])
            for val, code in [("0", 1), ("2", 0), ("-1", 2)]:
                buf = io.StringIO()
                with (
                    patch(
                        "sys.argv", ["hpc-validate", a, b, "--atol", val, "--rtol", "0"]
                    ),
                    redirect_stdout(buf),
                    redirect_stderr(buf),
                ):
                    self.assertEqual(cli.validate(), code)
                self.assertIsInstance(json.loads(buf.getvalue()), dict)
