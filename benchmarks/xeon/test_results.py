"""Offline checks for the published Linux reports."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import report_tables
from xeon import overview as x, tables


class Results(unittest.TestCase):
    def test_release(self):
        tables.verify(HERE.parents[1])
        self.assertEqual(sum(g["matches"] for results in x.lab_reports().values()
                             for g in results.values()), 112)
        for report in x.read("calls.json")["runs"]:
            for side in ("original", "wide80"):
                groups = [item[side] for item in report["groups"].values()]
                self.assertEqual(sum(g["valid_batches"] for g in groups), 24)
                self.assertEqual(sum(g["calls_in_valid_batches"] for g in groups), 124)

    def test_visible_values(self):
        root = ET.fromstring("<root>" + report_tables.cpu() + "</root>")
        self.assertEqual(len(root), 6)
        data = x.lab_reports()
        for variant in x.WEIGHTS:
            by_lang = x.matrix_report(variant)
            for key in (*x.LANGS, "lab"):
                extended = key != "lab"
                cls = f"cpu-grid {variant} {key}" if extended else f"cpu-lab {variant}"
                rows = root.find(f"./div[@class='{cls}']").findall(".//tbody/tr")
                groups = by_lang[key] if extended else data[variant]
                labels = x.TASKS if extended else x.LAB
                self.assertEqual(len(rows), len(labels))
                for row, (name, title) in zip(rows, labels.items()):
                    self.assertEqual(row.findtext("th"), title)
                    g = groups[name]
                    a, b = g["original"], g["volna"]
                    cells = [td.text for td in row.findall("td")]
                    self.assertEqual(cells[:6], [
                        f'{a["decode_tps"]:.1f}', f'{b["decode_tps"]:.1f}',
                        f'{g["speedup"]:.2f}×' if g["speedup"] else "—",
                        f'{a["ttft_ms"]:.1f} → {b["ttft_ms"]:.1f}',
                        f'{a["wall_ms"]:.1f} → {b["wall_ms"]:.1f}',
                        f'{g["matches"]}/{g["pairs"]}'])
                    if extended:
                        self.assertEqual(cells[6:], [
                            "—" if b["valid"] is None else f'{b["valid"]}/{g["pairs"]}',
                            f'{b["eos"]}/{g["pairs"]}'])

    def test_tamper(self):
        real = x.read
        for filename, check, mutations in [
            ("results.json", x.lab_reports, [
                lambda d: d["runs"][0]["groups"]["code"]["rounds"][0]["original"].update(total_ms=1),
                lambda d: d["runs"][1]["groups"]["text"].update(speedup=8),
                lambda d: d["runs"][1].update(model_sha256="0"*64)]),
            ("matrix-original.json", lambda: x.matrix_report("original"), [
                lambda d: d["pairs"][0]["volna"].update(decode_tps=900),
                lambda d: d["pairs"][0].update(match=not d["pairs"][0]["match"]),
                lambda d: d["pairs"].pop()])]:
            for change in mutations:
                with self.subTest(filename=filename, change=change):
                    data = real(filename)
                    change(data)
                    with patch.object(x, "read", lambda path: data if path == filename else real(path)):
                        with self.assertRaises(ValueError):
                            check()

    def test_one_difference_hides_only_one_ratio(self):
        real = x.read
        data = real("matrix-original.json")
        p = next(p for p in data["pairs"] if p["match"])
        p["match"] = False
        p["volna"]["signature"] = "0"*64
        with patch.object(x, "read", lambda path: data if path == "matrix-original.json" else real(path)):
            groups = x.matrix_report("original")
        self.assertIsNone(groups[p["lang"]][p["category"]]["speedup"])


if __name__ == "__main__":
    unittest.main()
