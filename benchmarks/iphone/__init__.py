"""Render external references separately from benchmarks run with Volna."""
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "results.json").read_bytes())
LIQUID = DATA["liquid_ai"]
PRIVATE_MIND = DATA["private_mind"]


def rows(ru=False):
    for r in LIQUID["rows"]:
        base, sampled, greedy = r["plain_card"], r["dflash2_card"], r["dflash2_greedy"]
        # Only the two 'card' runs use matching sampling settings.
        numbers = [f"{base:.1f}", f"{sampled:.1f}", f"{sampled/base:.2f}×", f"{greedy:.1f}"]
        bench = r["benchmark"]
        if ru:
            numbers = [s.replace(".", ",") for s in numbers]
            bench = bench.replace("50 quick", "50, короткий тест").replace("2,320 text", "2 320 текстовых").replace("600 vision", "600 с изображениями")
        yield (r["device"], r["model"], bench, *numbers)


def verify(root):
    for page, ru in [(HERE/"README.md", False), (HERE.parent/"README.md", False),
                     (root/"docs/README.ru.md", True)]:
        contents = page.read_text(encoding="utf-8")
        for row in rows(ru):
            if contents.count("| " + " | ".join(row) + " |") != 1:
                raise ValueError(f"Incorrect iPhone reference table in {page}")
        for url in (LIQUID["source"], LIQUID["method"], PRIVATE_MIND["source"]):
            if url not in contents:
                raise ValueError(f"Missing source in {page}")
        for r in PRIVATE_MIND["rows"]:
            if f'≈{r["approx_tps"]}' not in contents:
                raise ValueError(f"Missing Private Mind reference in {page}")
    for page, ru, english_only in [(HERE/"README.md", False, False), (root/"README.md", False, True),
                                    (root/"docs/README.ru.md", True, False)]:
        content = page.read_text(encoding="utf-8")
        for row in device_rows(ru, english_only):
            if content.count("| " + " | ".join(row) + " |") != 1:
                raise ValueError(f"Incorrect iPhone 15 Pro measurement in {page}")
    print("Checked Volna Lab device timings and the separate external iPhone references.")


def device_rows(ru=False, english_only=False):
    """Calculate both ratios from raw per-request times before rounding."""
    from math import isclose
    data = json.loads((HERE / "iphone-15-pro.json").read_bytes())
    if (data["simulated"] is not False or data["status"] != "done" or data.get("error")
            or data["suite"] != "paired" or data["treeWidth"] != 8
            or data["hardware"] != "iPhone 15 Pro" or data["backend"] != "Apple A17 Pro GPU"):
        raise ValueError("Expected a completed A17 Pro run")
    prompts = ["prose_ru", "prose_en", "ru_truck_eta", "en_truck_eta", "ru_check_stock", "en_check_stock"]
    if [r["id"] for r in data["rows"]] != prompts:
        raise ValueError("Incomplete or reordered iPhone run")
    for r in data["rows"]:
        key = r["id"]
        a, b = r["baseline"], r["optimized"]
        text, trucks = key.startswith("prose"), "truck" in key
        lang = (key[-2:] if text else key[:2]).upper()
        expected = 192 if text else 150 if trucks else 140
        if (not r["exact"] or r.get("firstDifference") or r["lang"] != lang
                or r["mode"] != ("Flow" if text else "Wide80") or a["maxWidth"] != 1
                or b["maxWidth"] != (8 if text else 80) or b["verificationPasses"] < 1):
            raise ValueError(f"Wrong mode or token mismatch in {key}")
        for m in (a,b):
            if (m["gpuLayers"] != 31 or m["totalLayers"] != 31 or m["tokens"] != expected
                    or m["reason"] != ("limit" if text else "eos") or (not text and m["valid"] is not True)
                    or m["thermalStart"] != "умеренный" or m["thermalEnd"] != "умеренный"
                    or not 0 < m["decodeMS"] < m["elapsedMS"]):
                raise ValueError(f"Invalid timing, thermal or correctness claim in {key}")
        x, y = [1000*(expected-1)/m["decodeMS"] for m in (a,b)]
        if not all(isclose(r[k],v) for k,v in (("original",x),("accelerated",y),("speedup",y/x))):
            raise ValueError(f"Incorrect rate in {key}")
        if english_only and lang != "EN":
            continue
        names = ("Текст", "Прибытие 5 машин", "Наличие 4 товаров") if ru else (
            "Prose", "5 truck arrival queries", "4 inventory checks")
        label = names[0 if text else 1 if trucks else 2]
        if not english_only:
            label += " · " + lang
        before, after = a["elapsedMS"], b["elapsedMS"]
        cells = [str(expected), f"{x:.1f}", f"{y:.1f}", f"{y/x:.2f}×",
                 f"{before:.0f} → {after:.0f}", f"{before/after:.2f}×"]
        yield [label] + [cell.replace(".",",") if ru else cell for cell in cells]
