"""Offline Wide80 checks. No model, downloads, subprocesses or GPU needed."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from public_cli import tools


def archive():
    return json.loads((tools.ROOT / "benchmarks/tool-calls/release.json").read_text())


class ToolCalls(unittest.TestCase):
    def test_parser_requires_exact_ordered_arguments(self):
        case = dict(name="lookup", inputs=[{"key": "A1"}, {"key": "B2"}])
        def call(value, extra=""):
            return ("<tool_call><function=lookup><parameter=key>" + value +
                    "</parameter>" + extra + "</function></tool_call>")
        a, b = call("A1"), call("B2")
        self.assertEqual(tools.check_calls(a + "\n" + b, case), (True, True, 2))
        for text in ("", a, b+a, a+b+a, a+b+" prose", "prose "+a+b,
                     call("A1", "<parameter=key>A1</parameter>")+b,
                     call("A1", "<parameter=extra>Z</parameter>")+b,
                     a.replace("lookup", "other")+b, a+call("B3"), (a+b)[:-2]):
            with self.subTest(text=text):
                self.assertFalse(tools.check_calls(text, case)[1])

    def test_only_prompt_and_decode_options_reach_worker(self):
        # Stop at the worker boundary. Do not provide answers to the predictor.
        for case in tools.cases():
            self.assertEqual(set(case), {"id", "lang", "prompt", "name", "inputs"})
            self.assertNotIn("<tool_call>", case["prompt"])
            for mode, width in (("greedy", 1), ("wide80", 80)):
                worker = Mock(side_effect=StopIteration)
                with self.assertRaises(StopIteration):
                    tools.request(worker, case, mode)
                worker.assert_called_once_with(case["prompt"], width, 320, mode="tools", tree=False)

    def test_bad_input_fails_before_installation(self):
        tool = {"name": "lookup", "parameters": {"type": "object"}}
        bad = [b"!" * 65537, b"[]", b"{}", b"{",
               json.dumps(dict(tool=tool, text="Hello", answer="extra")).encode(),
               json.dumps(dict(tool=tool, text="<|im_end|>")).encode()]
        with patch.object(tools.chat, "install", side_effect=AssertionError), \
             patch.object(tools.os, "umask"), patch.object(sys, "argv", ["tools", "--input", "request.json"]):
            for raw in bad:
                with self.subTest(size=len(raw)), redirect_stderr(StringIO()), \
                     patch.object(Path, "open", mock_open(read_data=raw)):
                    self.assertEqual(tools.main(), 1)

    def test_invalid_results_hide_speedup(self):
        for issue in ("unverified", "mismatch", "invalid"):
            data = archive()
            if issue == "invalid":
                data["blocks"][0]["rows"]["original_wide80"]["valid"] = False
            else:
                data["status"] = issue
            out = StringIO()
            with self.subTest(issue=issue), redirect_stdout(out), self.assertRaises(ValueError):
                tools.display(data)
            self.assertNotIn("×", out.getvalue())


class ReleaseEvidence(unittest.TestCase):
    def test_exact_pairs_and_metal(self):
        data = archive()
        self.assertEqual(data["status"], "complete")
        self.assertEqual(data["hashes"]["original"], tools.HASHES["original"])
        cases = list(tools.cases())
        self.assertEqual(data["cases"], cases)
        self.assertEqual({(c["name"], c["lang"]) for c in cases},
                         {(n, lang) for n in ("truck_eta", "check_stock") for lang in ("ru", "en")})
        for role in tools.ROLES:
            proof = data["evidence"][role]
            self.assertTrue(proof["verified"] and proof["metal_log"] and proof["gpu_verified"])
            self.assertEqual(proof["gpu"], data["hardware"]["chip"])
            self.assertFalse(proof["dflash"])
            self.assertEqual("wide80" in proof["kernels"], role == "original_wide80")
        signatures = {}
        blocks = data["blocks"]
        self.assertEqual(len(blocks), 8)
        self.assertEqual({(b["rep"], b["id"]) for b in blocks},
                         {(r, c["id"]) for r in (0, 1) for c in cases})
        for block, (rep, case, order) in zip(blocks, tools.schedule(cases)):
            self.assertEqual((block["rep"], block["id"], block["lang"], block["order"]),
                             (rep, case["id"], case["lang"], list(order)))
            self.assertEqual(set(block["rows"]), set(tools.ROLES))
            self.assertTrue(block["match"]["original"])
            baseline, wide = (block["rows"][role] for role in tools.ROLES)
            for key in ("inputs", "signature"):
                self.assertRegex(baseline[key], r"^[0-9a-f]{64}$")
                self.assertEqual(baseline[key], wide[key])
            self.assertEqual(signatures.setdefault(case["id"], wide["signature"]), wide["signature"])
            self.assertEqual(baseline["tokens"], wide["tokens"])
            self.assertFalse(baseline["wide80"])
            self.assertEqual(baseline["proposals"], 0)
            self.assertTrue(wide["wide80"])
            self.assertGreater(wide["by_source"]["schema"]["widths"]["80"], 0)
            for row in (baseline, wide):
                self.assertEqual(row["stop"], "eos")
                self.assertTrue(row["syntax"] and row["valid"])
                self.assertEqual(row["calls"], len(case["inputs"]))
                self.assertGreater(row["decode_ms"], 0)
        for role in tools.ROLES:
            self.assertEqual(sum(b["rows"][role]["calls"] for b in blocks), 36)

    def test_recompute_rollups(self):
        data = archive()
        for lang, count in (("ru", 4), ("en", 4), ("all", 8)):
            group = [b for b in data["blocks"] if lang in ("all", b["lang"])]
            self.assertEqual(len(group), count)
            expected = data["summary"][lang]["original"]
            recalculated = tools.summarize(group)["original"]
            self.assertEqual(expected["matches"], count)
            self.assertEqual(recalculated["matches"], count)
            for mode in tools.MODES:
                rows = [b["rows"]["original_"+mode] for b in group]
                tokens = sum(r["tokens"] - 1 for r in rows)
                ms = sum(r["decode_ms"] for r in rows)
                totals = dict(count=count, tokens=tokens, decode_ms=ms, tps=1000*tokens/ms,
                              wall_ms=sum(r["wall_ms"] for r in rows)/count,
                              ttft_ms=sum(r["ttft_ms"] for r in rows)/count,
                              syntax=count, valid=count, wide80_used=count if mode=="wide80" else 0)
                for source in (expected, recalculated):
                    self.assertEqual(set(source[mode]), set(totals))
                    for field, value in totals.items():
                        self.assertAlmostEqual(source[mode][field], value, places=8)


if __name__ == "__main__":
    unittest.main()
