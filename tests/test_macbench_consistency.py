"""Server-only semantic checks against public Mac telemetry."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macbench import consistency, schema


def standard():
    return json.loads((ROOT/"diagnostics/macbench/m4-max-standard/share.json").read_text())


def valid(p):
    schema.validate(p)
    consistency.check(p)


def early_eos(suite):
    p = standard()
    p["suite"] = suite
    rounds = 2 if suite=="standard" else 1
    n = schema.SUITES[suite]
    # Different lengths by language, same sequences for all implementations.
    ru, en = 213*rounds, 307*rounds
    for i,row in enumerate(p["runs"]):
        r, e = 81.15499+i, 281.53499+i
        seconds = ru/r + en/e
        row.update(responses=n, matches=n, tokens=ru+en+n,
                   ru_tps=round(r,2), en_tps=round(e,2), tps=round((ru+en)/seconds,2),
                   ttft_ms=40, wall_ms=round(40+1000*seconds/n,2),
                   gpu_watts=None, joules_1k=None, gpu_top_pct=None, thermal_max=None,
                   temp_start_c=None, temp_end_c=None, temp_peak_c=None)
    return p


class TestConsistency(unittest.TestCase):
    def test_real_standard_and_optional_sensors(self):
        valid(standard())
        for suite in schema.SUITES:
            valid(early_eos(suite))

    def test_invalid_relationships(self):
        for changes in (dict(ru_tps=200), dict(wall_ms=80), dict(ttft_ms=250),
                        dict(thermal_max=2), dict(temp_peak_c=None),
                        dict(temp_peak_c=10),dict(temp_start_c=99),
                        dict(joules_1k=1),dict(gpu_watts=None),dict(joules_1k=None),
                        dict(ttft_ms=52.211)):
            with self.subTest(changes):
                p=standard()
                p["runs"][0].update(changes)
                schema.validate(p)
                with self.assertRaises(ValueError):
                    consistency.check(p)

    def test_missing_repeat(self):
        p=early_eos("standard")
        for row in p["runs"]:
            row["tokens"]-=1
        with self.assertRaisesRegex(ValueError,"repeated"):
            valid(p)

    def test_common_language_split(self):
        p=early_eos("quick")
        q=deepcopy(p)
        for row in q["runs"]:
            row["ru_tps"],row["en_tps"]=row["en_tps"],row["ru_tps"]
        valid(q)
        p["runs"][2]=q["runs"][2]
        with self.assertRaisesRegex(ValueError,"language"):
            valid(p)

    def test_no_assumption_that_flow_is_fastest(self):
        p=standard()
        p["runs"].reverse()
        for row,mode in zip(p["runs"],schema.MODES):
            row["mode"]=mode
        valid(p)


if __name__ == "__main__":
    unittest.main()
