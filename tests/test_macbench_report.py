"""Offline report tests against synthetic fixtures and the archived v1 summary."""
import json
from pathlib import Path
import sys
import unittest
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from macbench import report, schema


def example(suite="standard"):
    count = schema.SUITES[suite]
    payload = dict(protocol=schema.PROTOCOL, model=schema.MODEL, suite=suite, power="ac", low_power=False,
                   hardware=dict(chip="Apple M3 Pro", device="MacBook Pro", ram_gb=36, gpu_cores=18, macos=15),
                   runs=[])
    series = {}
    rounds = 2 if suite == "standard" else 1
    for i, mode in enumerate(schema.MODES):
        traces = [[50 + 2*i + j + k*(1+i*.3) for k in range(count//rounds+1)] for j in range(rounds)]
        series[mode] = traces
        payload["runs"].append(dict(mode=mode, responses=count, matches=count, tokens=count*192, tps=100+i*20,
            ru_tps=99+i*20, en_tps=101+i*20, ttft_ms=45.6, wall_ms=45.6+191000/(100+i*20),
            temp_start_c=sum(t[0] for t in traces)/rounds, temp_end_c=sum(t[-1] for t in traces)/rounds,
            temp_peak_c=max(t[-1] for t in traces), gpu_watts=22+i, joules_1k=220-i*20,
            gpu_top_pct=96.2, thermal_max=0))
    schema.validate(payload)
    return payload, series


def variant_example(family, variant):
    payload, traces = example()
    if family != "text" or variant != "original":
        payload.update(protocol=schema.PROTOCOL_V2, model=schema.MODELS[family], variant=variant)
    for row, mode in zip(payload["runs"], schema.modes(family)):
        if mode != row["mode"]:
            traces[mode] = traces.pop(row["mode"])
            row["mode"] = mode
    schema.validate(payload)
    return payload, traces


def extended_example(family="text", variant="original"):
    payload, traces = variant_example(family, variant)
    payload.update(protocol=schema.PROTOCOL_V3, variant=variant, workloads=[])
    for task in schema.WORKLOADS:
        n = 6 if task == "prose" else 4
        for lang in schema.LANGUAGES:
            payload["workloads"].append(dict(
                category=task, lang=lang, n=n, original_tps=100, tps=150 if lang == "en" else 95,
                original_wall_ms=1350, wall_ms=950, matches=n, valid=None if task == "prose" else n,
                completed=n, thermal_max=0, peak_c=72.5))
    schema.validate(payload)
    return payload, traces


class MacReportTest(unittest.TestCase):
    def test_archived_v1_is_reproducible(self):
        directory = Path(__file__).resolve().parents[1]/"diagnostics/macbench/m4-max-standard"
        data = json.loads((directory/"details.json").read_bytes())
        html = report.render(data["summary"], data["temperatures"])
        self.assertEqual(html.encode(), (directory/"report.html").read_bytes())

    def test_all_six_variants(self):
        items = []
        for family, model in schema.MODELS.items():
            for variant in schema.VARIANTS:
                payload, traces = variant_example(family, variant)
                items.append((payload, f"{family}-{variant}/report.html"))
                html = report.render(payload, traces)
                self.assertIn(model, html)
                self.assertIn("Original generates one token at a time", html)
                self.assertNotIn("Greedy", html)
                if payload["protocol"] == schema.PROTOCOL_V2:
                    self.assertIn(("Stock" if variant == "original" else "Heretic") + " weights · Text only", html)
                self.assertIn("1.40×", html)
                self.assertEqual(html.count("<circle "), 3*2*13)
                if family == "omni":
                    self.assertIn("Spark vs. Original", html)
                    self.assertIn("Fusion and Spark use DSpark", html)
                    self.assertIn("Round 2 Spark", html)
                    self.assertNotIn("Flow", html)
                else:
                    self.assertIn("Fast and Flow use DFlash2", html)
        html = report.overview(items)
        self.assertEqual(html.count("<tbody>"), 6)
        self.assertEqual(html.count("1.40×"), 6)
        for payload, href in items:
            self.assertIn(f'href="{href}"', html)
            self.assertIn(payload["model"] + " · " + ("Stock weights" if payload.get("variant", "original") == "original" else "Heretic weights"), html)
        for label in ("Text only", "RU", "EN", "Start °C", "End °C", "Peak °C", "GPU W",
                      "Spark", "Flow", "99.0", "101.0", "50.5", "62.5", "63.0", "24/24"):
            self.assertIn(label, html)
        for fragment in ("<script", "<iframe", "<form", "src=", "https://", "http://", "url("):
            self.assertNotIn(fragment, html)

    def test_partial_report_with_mismatch_and_missing_sensor(self):
        p, traces = variant_example("omni", "heretic")
        p["runs"][1]["matches"] -= 1
        p["runs"][2]["temp_peak_c"] = None
        p.update(prompt="Do not publish")
        p["hardware"]["chip"] = '<img src="external">'
        traces["spark"][0][1] = None
        html = report.overview([(p, "omni-heretic/report.html")])
        self.assertIn("23/24", html)
        self.assertIn("&lt;img", html)
        self.assertNotIn("<img", html)
        for page in (html, report.render(p, traces)):
            self.assertNotIn("Do not publish", page)
            self.assertNotIn("×", page)
            self.assertIn("Token mismatch", page)
            self.assertIn('aria-label="Unavailable"', page)

    def test_extended_workloads_for_all_models(self):
        items = []
        for family in schema.MODELS:
            for variant in schema.VARIANTS:
                p, traces = extended_example(family, variant)
                items.append((p, f"{family}-{variant}/report.html"))
                html = report.render(p, traces)
                self.assertIn('href="#workloads"', html)
                self.assertIn("Wide80 handles tool calls", html)
                self.assertIn(("Spark" if family == "omni" else "Flow") + " handles the other five tasks", html)
                self.assertIn("No functions or generated code were executed", html)
                self.assertNotIn("Some task checks failed", html)
                self.assertNotIn("elevated thermal pressure", html)
                self.assertNotIn("<script", html)
                self.assertNotIn("https://", html)
                block = html[html.index('<div id="workloads">'):html.index("<footer>")]
                tables = ET.fromstring(block).findall(".//table")
                self.assertEqual(len(tables), 2)
                for table, lang, speed, ratio in zip(tables, ("English", "Russian"),
                                                     ("150.0", "95.0"), ("1.50×", "0.95×")):
                    self.assertEqual(table.get("aria-label"), lang + " workload results")
                    rows = table.findall("./tbody/tr")
                    self.assertEqual([r.findtext("th") for r in rows],
                                     ["Prose", "Math", "Python", "Tables", "JSON", "Tool calls"])
                    for i, row in enumerate(rows):
                        count = "4/4" if i else "6/6"
                        self.assertEqual(["".join(td.itertext()) for td in row.findall("td")],
                                         ["100.0 → "+speed, ratio, "1,350 → 950", count, count if i else "—",
                                          count, "72.5", "Nominal"])
        overview = report.overview(items)
        for _, href in items:
            self.assertIn(f'href="{href}"', overview)
            self.assertIn(f'href="{href}#workloads"', overview)

    def test_workload_mismatch_and_failed_checks_are_separate(self):
        p, traces = extended_example()
        p["workloads"][2].update(matches=3, tps=425, thermal_max=1)
        p["workloads"][-1].update(valid=0, tps=550, completed=1, peak_c=None, thermal_max=None)
        schema.validate(p)
        html = report.render(p, traces)
        self.assertIn("Some task checks failed", html)
        self.assertIn("elevated thermal pressure", html)
        self.assertNotIn("4.25×", html)
        self.assertIn("425.0", html)
        self.assertIn("5.50×", html)
        self.assertIn('class="issue">3/4', html)
        self.assertIn('class="issue">0/4', html)
        self.assertIn("1/4", html)
        self.assertEqual(html.count('aria-label="Unavailable"'), 5)

    def test_overview_link_allowlist(self):
        p, _ = variant_example("vl", "original")
        valid = "vl-original/report.html"
        for link in ("https://example.org", "//elsewhere", "../"+valid, valid+"?file=1",
                     valid+'" onclick="alert(1)', "vl-heretic/report.html", "text-original/report.html"):
            with self.subTest(link=link), self.assertRaises(ValueError):
                report.overview([(p,link)])
        with self.assertRaises(ValueError):
            report.overview([])
        with self.assertRaises(ValueError):
            report.overview([(p, valid), (p, valid)])

    def test_standard_offline(self):
        data, traces = example()
        html = report.render(data, traces)
        for label in ("Apple M3 Pro", "1.40×", "Token IDs matched", "Russian", "English",
                      "Round 1", "Round 2", "24/24", "@media print", "default-src 'none'"):
            self.assertIn(label, html)
        for fragment in ("<script", "<iframe", "<form", "src=", "https://", "http://", "url(", "Missing readings"):
            self.assertNotIn(fragment, html)
        self.assertEqual(html.count("<circle "), 3*2*13)

    def test_missing_and_degraded(self):
        data, traces = example("quick")
        data.update(power="battery", low_power=True)
        data["hardware"]["gpu_cores"] = None
        data["runs"][0]["thermal_max"] = 1
        data["runs"][1]["gpu_watts"] = None
        traces["flow"][0][2] = None
        html = report.render(data, traces)
        self.assertIn("Battery", html)
        self.assertIn("Low Power Mode on", html)
        self.assertIn("elevated thermal pressure", html)
        self.assertIn("Missing readings for GPU power, temperature", html)
        self.assertNotIn("Round 2", html)
        self.assertEqual(html.count("<circle "), 14)
        self.assertIn("No GPU temperature samples", report.render(data, {}))

    def test_mismatches_suppress_speedup(self):
        for field in ("matches", "tokens"):
            data, traces = example("quick")
            data["runs"][1][field] -= 1
            html = report.render(data, traces)
            self.assertNotIn("1.40×", html)
            self.assertNotIn("Tokens per second. Original", html)
            self.assertIn("Token mismatch", html)

    def test_escaping_and_allowlist(self):
        data, traces = example()
        data["hardware"]["chip"] = '<script>alert("hello")</script>'
        data.update(prompt="Message must stay private")
        html = report.render(data, traces)
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script", html)
        self.assertNotIn("Message must stay private", html)


if __name__ == "__main__":
    unittest.main()
