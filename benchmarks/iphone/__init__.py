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
    print("Checked external iPhone references and ratios against the local source data.")
