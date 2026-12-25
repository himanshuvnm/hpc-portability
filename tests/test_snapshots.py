"""Exercise installed entry points and the saved snapshot contract."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from hpc_portability.audit import capture, differences, load
from hpc_portability.report import render


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = capture("cpu", self.root)

    def invoke(self, *args, code=0):
        run = subprocess.run(args, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(run.returncode, code, run.stderr)
        return run.stdout

    def test_reference(self):
        self.assertTrue(self.data["ok"])
        self.assertLess(self.data["heat"]["max_abs"], 1e-5)
        self.assertFalse(self.data["probe"]["collective_tested"])
        self.assertNotIn(str(self.root), json.dumps(self.data))

    def test_round_trip(self):
        self.invoke("hpc-audit", "--device", "cpu", "--output", "a.json")
        snap = load(self.root / "a.json")
        self.assertTrue(snap["ok"])
        self.invoke("hpc-report", "a.json", "--output", "a.html")
        self.assertIn("Local checks passed", (self.root / "a.html").read_text(encoding="utf-8"))
        result = json.loads(self.invoke("hpc-diff", "a.json", "a.json"))
        self.assertEqual(result["changes"], {})

    def test_capacity(self):
        result = self.invoke("hpc-audit", "--device", "cpu", "--min-bytes", str(2**80), code=1)
        snap = json.loads(result)
        self.assertFalse(snap["probe"]["capacity_ok"])
        self.assertIn("Review failed checks", render(snap))

    def test_diff(self):
        target = json.loads(json.dumps(self.data))
        target["environment"]["arch"] = "other"
        target["probe"]["free_bytes"] += 1
        diff = differences(self.data, target)
        self.assertEqual(list(diff["changes"]), ["environment.arch"])
        self.assertTrue(diff["review"])

    def test_escape(self):
        self.data["environment"]["arch"] = "<script>"
        self.assertIn("&lt;script&gt;", render(self.data))
        self.assertNotIn("<script>", render(self.data))

    def test_bad_input(self):
        (self.root / "bad").write_text("{}")
        self.invoke("hpc-report", "bad", code=2)
        self.invoke("hpc-audit", "--device", "invalid", code=2)

    def test_preserve_output(self):
        path = self.root / "existing"
        path.write_text("keep")
        self.invoke("hpc-audit", "--device", "cpu", "--output", "existing", code=2)
        self.assertEqual(path.read_text(), "keep")

    def test_inconsistent_result(self):
        self.data["heat"]["ok"] = False
        path = self.root / "bad.json"
        path.write_text(json.dumps(self.data))
        with self.assertRaises(ValueError):
            load(path)
