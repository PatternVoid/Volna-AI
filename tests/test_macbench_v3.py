"""The workload extension contains only aggregate RU/EN measurements."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macbench import schema, share


class WorkloadSchemaTests(unittest.TestCase):
    def setUp(self):
        archive = ROOT/"diagnostics/macbench/m4-max-standard/share.json"
        self.old = json.loads(archive.read_bytes())
        rows = []
        for category in ("prose", "math", "python", "table", "json", "calls"):
            for lang in ("en", "ru"):
                n = 6 if category == "prose" else 4
                rows.append(dict(category=category, lang=lang, n=n, original_tps=200.0, tps=250.25,
                                 original_wall_ms=500, wall_ms=410.06, matches=n,
                                 valid=None if category == "prose" else 0, completed=n,
                                 thermal_max=None, peak_c=None))
        self.data = dict(deepcopy(self.old), protocol="volna-mac-v3", variant="original", workloads=rows)

    def test_versions_and_canonical_metrics(self):
        v2 = dict(self.old, protocol=schema.PROTOCOL_V2, variant="original")
        for original in (self.old, v2):
            self.assertEqual(json.loads(share.encode(original)), original)
            with self.assertRaises(ValueError):
                share.encode(dict(original, workloads=self.data["workloads"]))
        for family, model in schema.MODELS.items():
            for mode, row in zip(schema.modes(family), self.data["runs"]):
                row["mode"] = mode
            for variant in schema.VARIANTS:
                p = dict(self.data, model=model, variant=variant)
                raw = share.encode(p)
                self.assertLessEqual(len(raw), 8192)
                self.assertEqual(json.loads(raw), p)
                self.assertEqual(raw, share.encode(json.loads(raw)))
                self.assertIs(type(json.loads(raw)["workloads"][0]["original_tps"]), int)

    def test_order_and_count(self):
        rows = self.data["workloads"]
        for invalid in (None, {}, [], rows[:-1], rows+[rows[0]], rows[::-1], [rows[1]]+rows[1:],
                        rows[:-1]+["calls"]):
            with self.assertRaises(ValueError):
                share.encode(dict(self.data, workloads=invalid))
        for changes in (dict(suite="quick"), dict(protocol="volna-mac-v4"),
                        dict(answers=[]), dict(protocol=["volna-mac-v3"])):
            with self.assertRaises(ValueError):
                share.encode(dict(self.data, **changes))
        for missing in ("workloads", "variant"):
            with self.assertRaises(ValueError):
                share.encode({k:v for k,v in self.data.items() if k != missing})

    def test_matrix_mismatch_is_a_measurement(self):
        self.data["workloads"][0].update(matches=0, completed=0, thermal_max=3, peak_c=124.99)
        share.encode(self.data)
        self.data["runs"][-1]["matches"] -= 1
        with self.assertRaises(ValueError):
            share.encode(self.data)

    def test_reject_unexpected_fields_and_metrics(self):
        for key, value in (("text", "private"), ("n", 4.0), ("n", 5), ("lang", "de"),
                           ("category", "calls"), ("completed", True), ("completed", 5),
                           ("valid", None), ("valid", -1), ("matches", 5),
                           ("tps", 0), ("original_tps", 100001), ("tps", float("inf")),
                           ("original_wall_ms", 0), ("wall_ms", 3600001), ("wall_ms", 123.456),
                           ("peak_c", 11.99), ("peak_c", 125), ("peak_c", float("nan")),
                           ("thermal_max", 1.0), ("thermal_max", 4), ("thermal_max", False)):
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                p = deepcopy(self.data)
                p["workloads"][2][key] = value
                schema.validate(p)
        self.data["workloads"][0]["valid"] = 0
        with self.assertRaises(ValueError):
            schema.validate(self.data)
        del self.data["workloads"][0]["valid"]
        with self.assertRaises(ValueError):
            schema.validate(self.data)


if __name__ == "__main__":
    unittest.main()
