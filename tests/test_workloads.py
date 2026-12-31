"""Offline checks for standard benchmark workload collection and failure handling."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macbench import cli, schema, share, workloads
from benchmarks import summarize
from benchmarks.test_matrix import fixture


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.measurement = json.loads((ROOT/"benchmarks/m4-max/text-original/details.json").read_bytes())
        self.payload = self.measurement["summary"]
        self.out = StringIO()

    def run_fixture(self, path, family, variant, hardware, calls):
        data = fixture(family, variant, "calls" if calls else "writing")
        data["hardware"] = hardware
        for proof in data["proof"].values():
            proof["gpu"] = hardware["chip"]
        data["power"][-1] = "battery"
        last = data["pairs"][-1]
        accelerated = last["rows"][data["mode"]]
        accelerated["after"]["low"] = True
        accelerated["after"]["thermal"] = 1
        last["match"] = False
        accelerated["signature"] = "f"*64
        path.write_text(json.dumps(data))

    def test_mixed_power_mismatch_and_no_text(self):
        with patch.object(summarize.matrix, "run", side_effect=self.run_fixture) as run, \
             patch.object(workloads.time, "sleep"), redirect_stdout(self.out):
            summary = workloads.collect(self.cache, self.payload)
            workloads.display(summary["workloads"])
        self.assertEqual([args.args[-1] for args in run.call_args_list], [True, False])
        self.assertEqual(summary["power"], "mixed")
        self.assertTrue(summary["low_power"])
        self.assertNotIn("workloads", self.payload)
        rows = summary["workloads"]
        self.assertEqual([(r["category"],r["lang"]) for r in rows],
                         [(c,l) for c in schema.WORKLOADS for l in schema.LANGUAGES])
        self.assertEqual(sum(r["matches"] for r in rows), 50)
        self.assertEqual(self.out.getvalue().count("×"), 10)
        self.assertEqual(max(r["thermal_max"] for r in rows), 1)
        raw = share.encode(summary)
        self.assertLessEqual(len(raw), 8192)
        for word in (b"prompt", b"answer", b"signature", b"/Users/", b"private", b"fan_rpm"):
            self.assertNotIn(word, raw)

    def test_invalid_or_incomplete_calls_keep_prose_and_stop_on_heat(self):
        for overheated in (False, True):
            def fail(path, family, variant, hardware, calls):
                self.assertTrue(calls)
                self.run_fixture(path, family, variant, hardware, calls)
                data = json.loads(path.read_bytes())
                if overheated:
                    data["pairs"][-1]["rows"]["wide80"]["after"]["thermal"] = 2
                else:
                    data["pairs"].pop()
                path.write_text(json.dumps(data))

            sample = (self.payload, self.measurement["temperatures"], self.measurement["blocks"])
            jobs = [("text","original"), ("text","heretic")] if overheated else [("text","original")]
            with self.subTest(overheated=overheated), patch.object(cli,"CACHE",self.cache), \
                 patch.object(cli, "plan", return_value=jobs), patch.object(cli.subprocess,"run"), \
                 patch.object(cli.measure,"run",return_value=sample) as prose, \
                 patch.object(summarize.matrix, "run",side_effect=fail) as run, \
                 patch.object(workloads.time,"sleep"), patch.object(share,"upload",return_value=("ok", True)) as post, \
                 redirect_stdout(self.out), redirect_stderr(self.out):
                self.assertEqual(cli.execute(cli.options([]), False), 1)
                prose.assert_called_once()
                run.assert_called_once()
                post.assert_called_once_with(self.payload)
                self.assertIn("Keeping only the prose report", self.out.getvalue())
        self.assertIn("thermal pressure", self.out.getvalue())

    def test_skip_matrix_and_old_retries(self):
        sample = (self.payload, self.measurement["temperatures"], self.measurement["blocks"])
        with patch.object(cli,"CACHE",self.cache), patch.object(cli, "plan", return_value=[("text","original")]), \
             patch.object(cli.subprocess,"run"), patch.object(cli.measure,"run",return_value=sample), \
             patch.object(workloads,"collect") as collect, patch.object(share,"upload",return_value=("ok", True)) as post, \
             redirect_stdout(self.out), redirect_stderr(self.out):
            self.assertEqual(cli.main(["--standard","--local","--prose-only"]), 0)
            post.assert_not_called()
            path = next(self.cache.rglob("share.json"))
            self.assertEqual(cli.main(["--send", str(path)]), 0)
            post.assert_called_once_with(self.payload)
            collect.assert_not_called()
            with self.assertRaises(SystemExit):
                cli.options(["--send", str(path), "--prose-only"])


if __name__ == "__main__":
    unittest.main()
