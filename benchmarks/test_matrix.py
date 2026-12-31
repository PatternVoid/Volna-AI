"""Run with python3 -B benchmarks/test_matrix.py. Uses synthetic workers and no models."""
from contextlib import redirect_stdout
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize as stats


def digest(value):
    return sha256(value.encode()).hexdigest()


def fixture(family="text", variant="original", suite="writing"):
    calls = suite == "calls"
    mode = "wide80" if calls else ("spark" if family == "omni" else "flow")
    roles = ["greedy", mode]
    hw = dict(chip="Apple M3", device="MacBook Air", gpu_cores=10, ram_gb=16, macos=15)
    data = dict(family=family, variant=variant, mode=mode, hardware=hw, status="done",
                cap=320 if calls else 192, power=["ac", "ac"], start="private timestamp",
                end="private timestamp", pairs=[], proof={})
    for role in roles:
        tree = role in ("flow", "spark")
        kernels = ["tree8"] if tree else ["wide80"] if role == "wide80" else []
        data["proof"][role] = dict(gpu=hw["chip"], gpu_layers=25, total_layers=25, gpu_verified=True,
                                    metal_log=True, dflash=tree, feature_transport="device" if tree else None,
                                    kernels=kernels)
    for i, trial in enumerate(stats.matrix.trial_list(family, calls)):
        cat, lang, index, reverse, task = trial
        order = roles[::-1] if reverse else roles
        pair = dict(category=cat, lang=lang, index=index, order=order, match=True, rows={})
        for role in order:
            original = role == "greedy"
            count = 161 if calls else 192 if cat == "prose" else 100+i
            decode = (600+i*10) if original else (240+i*6)
            before = dict(temp=60.0, channels=4, thermal=0, low=False, fan_rpm=None)
            row = dict(tokens=count, stop="limit" if count == 192 else "eos", signature=digest(str(i)),
                       prompt_tokens=80, ttft_ms=30, decode_ms=decode, wall_ms=decode+32,
                       passes=count-1 if original else 2, before=before, after=dict(before, temp=64.5))
            if calls:
                by = {"greedy": dict(passes=160, emitted=160, widths={"1": 160})} if original else {
                    "schema": dict(passes=2, emitted=160, widths={"80": 2})}
                row.update(valid=True, syntax=True, calls=len(task["inputs"]), inputs=digest(task["prompt"]),
                           wide80=not original, proposals=0 if original else 2, by_source=by)
            elif cat != "prose":
                row["answer"] = "x = 'private answer'" if cat == "python" else "private answer"
            pair["rows"][role] = row
        data["pairs"].append(pair)
    return data


class MatrixTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root/"input"
        self.src.mkdir()
        self.out = self.root/"summary"

    def save(self, data, suite="writing"):
        path = self.src / f"{data['family']}-{data['variant']}-{suite}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def read(self, filename):
        with (self.out/filename).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_complete_matrix_and_privacy(self):
        for family in ("text", "vl", "omni"):
            for variant in ("original", "heretic"):
                for suite in ("calls", "writing"):
                    self.save(fixture(family, variant, suite), suite)
        with redirect_stdout(io.StringIO()):
            stats.export(self.src, self.out)
        self.assertEqual({p.name for p in self.out.iterdir()}, {"pairs.csv", "summary.csv"})
        pairs = self.read("pairs.csv")
        cells = self.read("summary.csv")
        self.assertEqual((len(pairs), len(cells)), (312, 72))
        for path in self.out.iterdir():
            text = path.read_text(encoding="utf-8")
            for secret in ("answer", "timestamp", "fan_rpm", "private"):
                self.assertNotIn(secret, text)
        for cell in cells:
            self.assertEqual(cell["matches"], cell["n"])
            self.assertGreater(float(cell["speedup"]), 1)
            if cell["category"] == "prose":
                self.assertEqual((cell["valid"], cell["completed"]), ("", "0"))
            if cell["category"] == "calls":
                self.assertEqual((cell["wide80"], cell["valid"]), ("4", "4"))
            if cell["category"] == "python":
                self.assertEqual(cell["valid"], "4")
        with self.assertRaises(FileExistsError):
            stats.export(self.src, self.out)

    def test_selected_run_optimized_cli(self):
        data = fixture("omni", "heretic", "calls")
        self.save(data, "calls")
        proc = subprocess.run([sys.executable, "-B", "-O", HERE/"summarize.py", self.src, self.out],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(self.read("summary.csv")), 2)
        self.assertEqual(len(self.read("pairs.csv")), 8)

    def test_ratio_of_totals(self):
        rows = stats.pairs_for(fixture(), "text", "original", "writing")
        group = [r for r in rows if r["category"] == "prose" and r["lang"] == "ru"]
        group[0]["decode_ms"] = 1500
        cell, = stats.summarize(group)
        self.assertAlmostEqual(cell["tps"], 1000*6*191/sum(r["decode_ms"] for r in group))
        self.assertAlmostEqual(cell["speedup"], cell["tps"]/cell["original_tps"])
        self.assertEqual(cell["peak_c"], 64.5)
        self.assertEqual(cell["passes"], 12)

    def test_mismatch_only_hides_one_ratio(self):
        data = fixture()
        pair = next(p for p in data["pairs"] if p["category"] == "python")
        pair["match"] = False
        pair["rows"]["flow"].update(signature=digest("different"), answer="def invalid(")
        self.save(data)
        log = io.StringIO()
        with redirect_stdout(log):
            stats.export(self.src, self.out)
        self.assertIn("mismatch", log.getvalue())
        bad, = [r for r in self.read("summary.csv") if not r["speedup"]]
        self.assertEqual((bad["category"], bad["matches"], bad["original_valid"], bad["valid"]),
                         ("python", "3", "4", "3"))
        mismatch, = [r for r in self.read("pairs.csv") if r["match"] == "0"]
        self.assertNotEqual(mismatch["signature"], mismatch["original_signature"])

    def test_power_and_missing_telemetry(self):
        data = fixture()
        data["power"] = ["ac", "battery"]
        for p in data["pairs"]:
            for row in p["rows"].values():
                for when in ("before", "after"):
                    row[when].update(temp=None, channels=0, thermal=None, low=None)
        data["pairs"][0]["rows"]["flow"]["after"].update(thermal=2, low=True)
        self.save(data)
        log = io.StringIO()
        with redirect_stdout(log):
            stats.export(self.src, self.out)
        self.assertIn("telemetry", log.getvalue())
        self.assertIn("thermal conditions", log.getvalue())
        first = self.read("summary.csv")[0]
        self.assertEqual((first["peak_c"], first["thermal_max"], first["power"], first["low_power"]),
                         ("", "2", "mixed", "1"))
        self.assertEqual(first["missing_temperatures"], "24")
        self.assertEqual(first["missing_thermal"], "23")
        self.assertTrue(first["speedup"])

    def test_reject_corrupt_records(self):
        for path, value in [
            (("proof", "flow", "gpu_verified"), False),
            (("proof", "flow", "kernels"), []),
            (("status",), "running"),
            (("pairs", 0, "match"), False),
            (("pairs", 0, "order"), ["flow", "greedy"]),
            (("pairs", 0, "index"), 4),
            (("pairs", 0, "rows", "flow", "tokens"), 42),
            (("pairs", 0, "rows", "flow", "decode_ms"), float("nan")),
            (("pairs", 0, "rows", "flow", "after", "temp"), 200),
            (("pairs", 0, "rows", "flow", "before", "thermal"), 5),
            (("pairs", 0, "rows", "flow", "signature"), digest("different")),
        ]:
            with self.subTest(path=path):
                data = fixture()
                node = data
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                self.save(data)
                with self.assertRaises(ValueError):
                    stats.export(self.src, self.out)
                self.assertFalse(self.out.exists())

    def test_reject_mixed_inputs_and_false_wide_markers(self):
        for change in (dict(inputs=digest("wrong")), dict(wide80=False), dict(calls=0)):
            data = fixture(suite="calls")
            data["pairs"][0]["rows"]["wide80"].update(change)
            with self.assertRaises(ValueError):
                stats.pairs_for(data, "text", "original", "calls")

    def test_reject_truncated_or_incomplete_run(self):
        data = fixture()
        data["pairs"].pop()
        self.save(data)
        with self.assertRaises(ValueError):
            stats.load(self.src)
        self.save(fixture())
        self.save(fixture("vl", suite="calls"), "calls")
        with self.assertRaises(ValueError):
            stats.load(self.src)


if __name__ == "__main__":
    unittest.main()
