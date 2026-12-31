"""Check the two language tables using the recorded timings, without a model or network."""
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from android import report as android
from benchmarks import iphone
from benchmarks.xeon.overview import matrix_report


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(file):
    return json.loads((ROOT / file).read_bytes())


@dataclass(frozen=True)
class Metric:
    tps: float
    ms: float


def pool(records, decode="decode_ms", elapsed="wall_ms"):
    """Combine time and decoded tokens first. Wall time is the mean per request."""
    check(records and all(1 < r["tokens"] and 0 < r[decode] <= r[elapsed] and isfinite(r[elapsed])
                          for r in records), "Invalid response time or token count")
    return Metric(1000 * sum(r["tokens"] - 1 for r in records) / sum(r[decode] for r in records),
                  mean(r[elapsed] for r in records))


def mac(lang):
    m = read("benchmarks/m4-max/text-original/details.json")
    t = read("benchmarks/tool-calls/release.json")
    check(t["status"] == "complete" and m["summary"].get("variant", "original") == "original" and
          m["summary"]["hardware"] == t["hardware"] and t["hardware"]["chip"] == "Apple M4 Max",
          "Unexpected Mac runs")
    prose = [[r for b in m["blocks"] if b["mode"] == mode for r in b["rows"] if r["lang"] == lang]
             for mode in ("greedy", "flow")]
    reference = {r["case"]: r["signature"] for r in prose[0]}
    for rows in prose:
        check(sorted(r["case"] for r in rows) == sorted([f"{lang}_{i}" for i in range(6)] * 2)
              and all(r["tokens"] == 192 and r["signature"] == reference[r["case"]] for r in rows),
              "Prose schedule or token check failed on Mac")
    blocks = [b for b in t["blocks"] if b["lang"] == lang]
    calls = [[b["rows"]["original_" + mode] for b in blocks] for mode in ("greedy", "wide80")]
    check(len(blocks) == 4 and {(b["id"], b["rep"]) for b in blocks}
          == {(lang + "_" + case, i) for case in ("check_stock", "truck_eta") for i in (0, 1)}
          and all(b["match"]["original"] for b in blocks), "Tool schedule on Mac")
    for a, b in zip(*calls):
        check(not a["wide80"] and b["wide80"] and a["signature"] == b["signature"]
              and a["inputs"] == b["inputs"] and all(r["valid"] and r["stop"] == "eos" for r in (a, b)),
              "Tool verification on Mac")
    return [pool(rows) for rows in prose], [pool(rows) for rows in calls], "12/12"


def xeon(lang):
    data = matrix_report("original")[lang]
    prose, calls = data["prose"], data["calls"]
    check(prose["matches"] == 3 and prose["pairs"] == 6 and prose["speedup"] is None,
          "Revisit prose discrepancy note")
    check(calls["matches"] == calls["pairs"] == calls["wide80"] == 4
          and all(calls[k]["valid"] == 4 for k in ("original", "volna")), "Xeon tool validity")
    def pair(group):
        return [Metric(group[key]["decode_tps"], group[key]["wall_ms"]) for key in ("original", "volna")]
    return pair(prose), pair(calls), "3/6"


def mobile(lang, samsung):
    if samsung:
        text = read("android/measurements/text.json")
        tools = read("android/measurements/paired.json")
        check(all(d["hardware"] == "samsung SM-G986B" and d["simulated"] is False for d in (text, tools))
              and text["textRestSeconds"] == 45 and text["build"] == tools["build"], "Samsung conditions")
        for data in (tools, text):
            table = android.render(data, partial=data is tools)
            check("withheld" not in table, "Samsung pair failed")
        rows = text["rows"] + tools["rows"]
    else:
        list(iphone.device_rows())  # Validates both languages, stops and the measured GPU.
        rows = read("benchmarks/iphone/iphone-15-pro.json")["rows"]
    subset = [r for r in rows if r["lang"] == lang.upper()]
    check(len(subset) == 3 and {r["id"] for r in subset} ==
          {"prose_" + lang, lang + "_truck_eta", lang + "_check_stock"}, "Missing mobile task")
    def pair(prose):
        return [pool([r[key] for r in subset if r["id"].startswith("prose_") == prose],
                     decode="decodeMS", elapsed="elapsedMS") for key in ("baseline", "optimized")]
    return pair(True), pair(False), "1/1"


def table(lang):
    ru = lang == "ru"
    heading = ("Устройство | Текст, ток/с | Текст × | Вызовы, ток/с | Вызовы × | Пакет, мс" if ru else
               "Device | Prose tok/s | Prose × | Tool calls tok/s | Calls × | Batch ms")
    lines = ["| " + heading + " |", "|:---|---:|---:|---:|---:|---:|"]
    for name, target, (prose, calls, exact) in (
        ("MacBook Pro · M4 Max", "text" if ru else "apple-m4-max-results", mac(lang)),
        ("Xeon Gold 5412U", "cpu", xeon(lang)),
        ("iPhone 15 Pro · A17 Pro", "iphone", mobile(lang, False)),
        ("Samsung · Exynos 990", "android", mobile(lang, True)),
    ):
        a, b = prose
        x, y = calls
        ratio = "— (" + exact + ")" if exact == "3/6" else f"{b.tps/a.tps:.2f}×"
        figures = (f"{a.tps:.1f} → {b.tps:.1f} | {ratio} | {x.tps:.1f} → {y.tps:.1f} | "
                   f"**{y.tps/x.tps:.2f}×** | {x.ms:.0f} → {y.ms:.0f} (−{1-y.ms/x.ms:.0%})")
        if ru:
            figures = figures.replace(".", ",")
        lines.append(f"| [{name}](#{target}) | {figures} |")
    return "\n".join(lines)


def check_android_article():
    article = (ROOT / "docs/ANDROID.md").read_text(encoding="utf-8")
    for filename in ("paired", "text"):
        data = read("android/measurements/" + filename + ".json")
        for row in data["rows"]:
            a, b = row["baseline"], row["optimized"]
            seconds = f'{a["elapsedMS"]/1000:.2f} → {b["elapsedMS"]/1000:.2f}'
            x, y = [1000*(r["tokens"]-1)/r["decodeMS"] for r in (a, b)]
            language = {"EN": "English", "RU": "Russian"}[row["lang"]]
            if filename == "text":
                cells = [language, f"**{x:.1f} tok/s**", f"{y:.1f} tok/s", seconds,
                         f'{a["steps"]} → {b["steps"]}']
            else:
                check(b["steps"] == 2, "Wide80 step count changed")
                label = "Four inventory checks" if "stock" in row["id"] else "Five truck arrival queries"
                cells = [label, language, f"{x:.1f} → {y:.1f}", seconds,
                         f'{(a["elapsedMS"]-b["elapsedMS"])/1000:.2f} s']
            check(article.count("| " + " | ".join(cells) + " |") == 1, "Android article " + row["id"])


def verify(lang):
    doc = "README.md" if lang == "en" else "docs/README.ru.md"
    contents = (ROOT / doc).read_text(encoding="utf-8")
    expected = table(lang)
    check(contents.count(expected) == 1, f"{doc} differs from the raw data. Expected\n{expected}")


if __name__ == "__main__":
    check_android_article()
    for language in ("en", "ru"):
        verify(language)
    print("Verified Android article and English and Russian platform tables.")
