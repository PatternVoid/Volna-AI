"""Recompute per-request rates on Android. Never report emulator speed."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

TASKS = {"prose_ru": "Prose RU", "prose_en": "Prose EN", "ru_truck_eta": "5 truck ETA queries RU",
         "en_truck_eta": "5 truck ETA queries EN", "ru_check_stock": "4 inventory checks RU",
         "en_check_stock": "4 inventory checks EN"}
SUITES = {"paired": list(TASKS), "text": [k for k in TASKS if k.startswith("prose_")],
          "tools": [k for k in TASKS if not k.startswith("prose_")]}
THERMAL_STOP = "Высокий нагрев. Дайте телефону остыть."

def render(data, *, partial=False):
    if data["platform"] != "Android" or data["suite"] not in SUITES:
        raise ValueError("Expected one Android paired, text or tools run")
    if partial:
        if data["status"] != "failed" or data.get("error") != THERMAL_STOP:
            raise ValueError("--partial requires a run stopped by the Android heat guard")
    elif data["status"] != "done" or data.get("error"):
        raise ValueError("Expected a complete run. Use --partial only after a thermal stop.")
    if data["treeWidth"] != 8 or data["threads"] != 4 or data["backend"] != "CPU · arm64-v8a":
        raise ValueError("Unexpected CPU settings")
    expected = SUITES[data["suite"]]
    if data.get("reverse"):
        expected = expected[::-1]
    ids = [r["id"] for r in data["rows"]]
    if not ids or ids != (expected[:len(ids)] if partial else expected):
        raise ValueError("Expected complete pairs in the order of this run")
    simulated = data["simulated"] is not False
    summary = [f"**{data['hardware']} · Android {data['os']} · {data['backend']}**", ""]
    if partial:
        summary += [f"**Partial {data['suite']} run. Thermal stop. Only {len(ids)}/{len(expected)} "
                    "completed pairs shown.**", ""]
    if simulated:
        summary += ["Emulator integration check. Timing omitted.", "", "| Task | Tokens | Checks |", "|---|---:|---|"]
    else:
        summary += ["| Task | Original tok/s | Volna tok/s | Decode gain | Request ms | Full gain | Checks |",
                    "|---|---:|---:|---:|---:|---:|---|"]
    # Earlier builds omitted these two fields. Reject missing metadata on just one arm.
    fields = {field for field in ("tokensSHA256", "repackedQ4")
              if any(field in r[arm] for r in data["rows"] for arm in ("baseline", "optimized"))}
    for r in data["rows"]:
        key = r["id"]
        text = key.startswith("prose")
        a,b = r["baseline"],r["optimized"]
        if not fields.issubset(a) or not fields.issubset(b):
            raise ValueError("Incomplete metadata for " + key)
        good = r["exact"] is True and not r.get("firstDifference") and a["reason"] == b["reason"] and a["tokens"] == b["tokens"]
        if "tokensSHA256" in fields:
            good &= a["tokensSHA256"] == b["tokensSHA256"] and bool(re.fullmatch(r"[0-9a-f]{64}", a["tokensSHA256"]))
        if "repackedQ4" in fields:
            good &= all(type(arm["repackedQ4"]) is int and arm["repackedQ4"] >= 0 for arm in (a, b))
            good &= a["repackedQ4"] == b["repackedQ4"]
        good &= a["maxWidth"] == 1 and a["steps"] == a["tokens"]-1 and a["verificationPasses"] == 0
        good &= b["maxWidth"] == (8 if text else 80) and b["verificationPasses"] > 0
        good &= r["mode"] == ("Tree8" if text else "Wide80")
        for arm,rate in ((a,"original"),(b,"accelerated")):
            good &= arm["gpuLayers"] == 0 and 1 < arm["tokens"] <= (192 if text else 320)
            good &= (arm["reason"] == "eos" or (text and arm["reason"] == "limit" and arm["tokens"] == 192))
            good &= text or arm.get("valid") is True
            good &= not any(arm[field] in ("высокий","критический") for field in ("thermalStart","thermalEnd"))
            if not 0 < arm["decodeMS"] < arm["elapsedMS"] < math.inf or not math.isclose(r[rate], 1000*(arm["tokens"]-1)/arm["decodeMS"],rel_tol=1e-6):
                raise ValueError("Inconsistent timing for " + key)
        checked = "passed" if good else "failed"
        if simulated:
            if "speedup" in r:
                raise ValueError("Unexpected emulator speedup claim")
            summary.append(f"| {TASKS[key]} | {b['tokens']} | {checked} |")
        elif good:
            ratio = r["accelerated"]/r["original"]
            if not math.isclose(r["speedup"],ratio,rel_tol=1e-6):
                raise ValueError("Inconsistent speedup for " + key)
            original,fast = a["elapsedMS"], b["elapsedMS"]
            summary.append(f"| {TASKS[key]} | {r['original']:.1f} | {r['accelerated']:.1f} | {ratio:.2f}× | "
                           f"{original:.0f} → {fast:.0f} | {original/fast:.2f}× | {checked} |")
        else:
            summary.append(f"| {TASKS[key]} | — | — | withheld | — | withheld | failed |")
    return "\n".join(summary)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Show completed pairs from one thermally stopped run")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        print(render(json.loads(args.report.read_text(encoding="utf-8")), partial=args.partial))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(str(exc))
