"""Check the 12 workload panels offline with python3 -B benchmarks/test_explorer.py."""
import csv
from itertools import product
import math
from pathlib import Path
import re
import sys
import unittest
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explorer


def group(row):
    return row["family"], row["variant"], row["lang"]


class WorkloadExplorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (HERE / "workloads/summary.csv").open(encoding="utf-8", newline="") as stream:
            cls.data = list(csv.DictReader(stream))

    def test_panels_match_csv(self):
        html = explorer.page(self.data)
        # Only parse the workload sections. Other reports can have their own tables.
        fragments = re.findall(r'<section\b[^>]*\bid="panel-(?:text|vl|omni)-(?:original|heretic)-(?:en|ru)"'
                               r'[^>]*>.*?</section>', html, re.S)
        panels = [ET.fromstring(s.replace("<br>", "<br/>")) for s in fragments]
        self.assertEqual(len(panels), 12)
        by_id = {p.attrib["id"]: p for p in panels}
        self.assertEqual(len(by_id), 12)
        self.assertEqual(len(self.data), 72)
        for keys in product(("text", "vl", "omni"), ("original", "heretic"), ("en", "ru")):
            with self.subTest(panel=keys):
                family, variant, lang = keys
                panel_id = "panel-" + "-".join(keys)
                panel = by_id[panel_id]
                selector = " ~ ".join(f"#pick-{key}:checked" for key in keys)
                self.assertIn(selector + " ~ #" + panel_id + " {display:block}", html)
                title = (explorer.FAMILIES[family], explorer.VARIANTS[variant], explorer.LANGS[lang])
                self.assertEqual(panel.findtext("h2"), " · ".join(title))
                rows = [r for r in self.data if group(r) == keys]
                self.assertEqual({r["category"] for r in rows}, set(explorer.CATEGORIES))
                count = sum(int(r["n"]) for r in rows)
                exact = sum(int(r["matches"]) for r in rows)
                self.assertEqual(count, 26)
                self.assertEqual(panel.findtext("p/strong"), f"{exact} / {count} exact replies")
                ceiling = max(float(r[k]) for r in rows for k in ("original_tps", "tps"))
                rendered = panel.findall(".//tbody/tr")
                self.assertEqual(len(rendered), 6)
                workloads = {tr.find("th").text: tr for tr in rendered}
                for r in rows:
                    with self.subTest(category=r["category"]):
                        self.check_row(workloads[explorer.CATEGORIES[r["category"]]], r, ceiling)
                elevated = [explorer.CATEGORIES[r["category"]] for r in rows if int(r["thermal_max"]) > 0]
                notices = " ".join(p.text or "" for p in panel.findall("p"))
                self.assertEqual("Elevated macOS" in notices, bool(elevated))
                for name in elevated:
                    self.assertIn(name, notices)
                missing = sum(int(r["missing_temperatures"]) for r in rows)
                self.assertEqual("Unavailable temperature samples" in notices, bool(missing))
                if missing:
                    self.assertIn(f"Unavailable temperature samples: {missing}.", notices)

    def check_row(self, tr, row, ceiling):
        count = int(row["n"])
        self.assertEqual(tr.findtext("th/small"), explorer.MODES[row["mode"]])
        rates, speed, first, wall, peak, exact, checks, eos = tr.findall("td")
        self.assertEqual(exact.text, f'{row["matches"]}/{count}')
        ratio = float(row["tps"]) / float(row["original_tps"])
        self.assertAlmostEqual(float(row["speedup"]), ratio)
        self.assertEqual(speed.text, f"{ratio:.2f}×")
        self.assertEqual(speed.get("class"), "warn" if ratio < 1 else "ok")
        bars = rates.findall("div")
        self.assertEqual(len(bars), 2)
        for i, prefix in enumerate(("original_", "")):
            rate = float(row[prefix + "tps"])
            self.assertTrue(0 < rate < 100000)
            self.assertEqual(bars[i].findtext("span"), f"{rate:.1f}")
            self.assertEqual(bars[i].find("i").get("style"), f"width:{rate / ceiling * 100:.3f}%")
            for cell, key, digits in ((first, "ttft_ms", 1), (wall, "wall_ms", 0), (peak, "peak_c", 1)):
                value = float(row[prefix + key])
                self.assertTrue(math.isfinite(value))
                self.assertEqual(cell[i].text, f"{value:.{digits}f}")
            for cell, key in ((checks, "valid"), (eos, "completed")):
                value = row[prefix + key]
                if value:
                    self.assertTrue(0 <= int(value) <= count)
                self.assertEqual(cell[i].text, f"{value}/{count}" if value else "—")

    def test_missing_group_or_workload(self):
        missing = [r for r in self.data if group(r) != ("omni", "heretic", "ru")]
        for rows in (missing, self.data[:-1]):
            with self.subTest(size=len(rows)), self.assertRaises(ValueError):
                explorer.page(rows)

    def test_duplicate_at_full_size(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            explorer.page(self.data[:-1] + [dict(self.data[0])])

    def test_site_navigation_and_isolation(self):
        for route in ("index", "mac", "linux", "iphone", "community"):
            with self.subTest(route=route):
                html = explorer.page(self.data, route)
                self.assertNotIn("{{", html)
                self.assertNotIn("<script", html)
                self.assertEqual(html.count('aria-current="page"'), 1)
                for name in ("mac", "linux", "iphone", "community"):
                    self.assertIn(f'href="https://volna.patternvo.id/{name}"', html)
                for href in re.findall(r'href="#([^"]+)"', html):
                    self.assertIn(f'id="{href}"', html)
                mac = route in ("mac", "index")
                linux = route in ("linux", "index")
                self.assertEqual(html.count('class="panel"'), 12 if mac else 0)
                self.assertEqual(html.count('class="cpu-grid '), 4 if linux else 0)
                for anchor in ("reports", "tools", "media", "thermals", "standard"):
                    self.assertEqual(f'id="{anchor}"' in html, mac)
                self.assertEqual('id="cpu"' in html, linux)
                self.assertEqual("<!--community:start-->" in html, route == "community")
                self.assertEqual("<!--community:end-->" in html, route == "community")
                self.assertEqual('id="iphone"' in html, route == "iphone")
                if route == "iphone":
                    self.assertNotIn("Benchmark.command", html)
                    self.assertNotIn("Download ↗", html)
                    self.assertIn("EXTERNAL RESULTS", html)
                    self.assertIn("Volna on iPhone 15 Pro", html)
                    self.assertIn("964 tokens", html)
                    self.assertIn("<td>37.5</td><td>62.8</td><td>1.68×</td><td>5329 → 3270</td><td>1.63×</td>", html)
                    self.assertNotIn("We have no iPhone build", html)
                if route == "community":
                    self.assertNotIn("9.13×", html)
                    self.assertIn("--local", html)
                    self.assertIn("Waiting for comparable runs", html)
                if route == "index":
                    self.assertIn('class="legacy"', html)
                    self.assertIn('.legacy #cpu:not(:target)', html)
        with self.assertRaises(ValueError):
            explorer.page(self.data, "unknown")

    def test_external_iphone_rates(self):
        html = explorer.page(self.data, "iphone")
        expected = (("69.1", "246.0", "3.56×", "277.2"),
                    ("104.9", "395.6", "3.77×", "461.1"),
                    ("106.7", "352.3", "3.30×", "382.9"))
        for plain, sampled, gain, greedy in expected:
            self.assertEqual(f"{float(sampled)/float(plain):.2f}×", gain)
            self.assertIn(f"<td>{plain}</td><td>{sampled}</td><td>{gain}</td><td>{greedy}</td>", html)
            self.assertIn(f"<span>{gain}</span>", html)
        self.assertIn("≈40 tok/s", html)
        self.assertIn("≈20 tok/s", html)
        self.assertIn("&lt;0.5 s", html)
        self.assertNotIn("4.40×", html)
        self.assertNotIn("4.01×", html)

    def test_invalid_group_size_or_metric(self):
        for key, value in (("n", "7"), ("matches", "3.5"), ("tps", "100000"),
                           ("original_tps", "inf"), ("tps", "-1"), ("speedup", "0"), ("wall_ms", "nan"), ("wall_ms", "bad")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                explorer.page([dict(self.data[0], **{key: value})] + self.data[1:])


if __name__ == "__main__":
    unittest.main()
