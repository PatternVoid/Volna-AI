"""Summarize paired Volna Lab runs from one physical iPhone."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


TEXT = ("prose_ru", "prose_en")
TOOLS = ("ru_truck_eta", "en_truck_eta", "ru_check_stock", "en_check_stock")
SUITES = {"paired": TEXT + TOOLS, "text": TEXT, "tools": TOOLS,
          "smoke": ("prose_ru", "en_check_stock")}


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def pair(row, width, suite):
    key = row["id"]
    tools = key in TOOLS
    lang = (key[:2] if tools else key[-2:]).upper()
    if row["lang"] != lang or row["mode"] != ("Wide80" if tools else "Flow"):
        raise ValueError(f"{key} has an inconsistent mode or language")
    a, b = row["baseline"], row["optimized"]
    issues = set()
    rates = []
    fair = False
    cap = 320 if tools else (40 if suite == "smoke" else 192)
    for m, field in ((a, "original"), (b, "accelerated")):
        if type(m["tokens"]) is not int or not 2 <= m["tokens"] <= cap:
            raise ValueError(f"invalid token count in {key}")
        if not all(positive(m[t]) for t in ("ttftMS", "decodeMS", "elapsedMS")):
            raise ValueError(f"invalid timing in {key}")
        rate = 1000 * (m["tokens"] - 1) / m["decodeMS"]
        if not positive(row[field]) or not math.isclose(rate, row[field]):
            raise ValueError(f"inconsistent {field} rate in {key}")
        rates.append(rate)
        if type(m["gpuLayers"]) is not int or m["gpuLayers"] <= 0 or m["gpuLayers"] != m["totalLayers"]:
            issues.add("incomplete GPU offload")
        for state in (m["thermalStart"], m["thermalEnd"]):
            if state not in ("норма", "умеренный"):
                issues.add("high or unknown heat")
            fair |= state == "умеренный"
        if tools and (m.get("valid") is not True or m["reason"] != "eos"):
            issues.add("invalid calls")
        if m["reason"] not in ("limit", "eos") or (m["reason"] == "limit" and m["tokens"] != cap):
            issues.add("invalid stop")
    if (row["exact"] is not True or row.get("firstDifference") is not None
            or a["tokens"] != b["tokens"] or a["reason"] != b["reason"]):
        issues.add("mismatch")
    widths = (80,) if tools else ((8, 15) if width == 0 else (width,))
    if (a["verificationPasses"] != 0 or a["maxWidth"] != 1 or a["steps"] != a["tokens"] - 1
            or not 1 <= b["verificationPasses"] <= b["steps"] or b["maxWidth"] not in widths):
        issues.add("unconfirmed mode")
    gain = rates[1] / rates[0]
    if not issues and (not positive(row.get("speedup")) or not math.isclose(gain, row["speedup"])):
        raise ValueError(f"inconsistent speedup in {key}")
    return (*rates, gain, a["elapsedMS"], b["elapsedMS"]), issues, fair


def summarize(paths):
    profile = None
    starts = set()
    groups = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["simulated"] is not False or "simulat" in data["backend"].lower():
            raise ValueError(f"{path} is a simulator report. Only physical iPhones qualify.")
        if data["status"] != "done" or data.get("error"):
            raise ValueError(f"{path} is unfinished or failed")
        device = tuple(data[k] for k in ("hardware", "os", "backend"))
        suite, width = data["suite"], data["treeWidth"]
        if not all(isinstance(s, str) and s.strip() for s in device) or "GPU" not in device[2]:
            raise ValueError(f"{path} has incomplete device information")
        if type(width) is not int or width not in (0, 8, 15) or suite not in SUITES:
            raise ValueError(f"{path} has unknown benchmark settings")
        if profile and profile != (device, suite, width):
            raise ValueError("Use the same hardware, OS, GPU, suite and tree width for every run")
        profile = device, suite, width
        if not positive(data["started"]) or data["started"] in starts:
            raise ValueError(f"{path} has a missing or duplicate run time")
        starts.add(data["started"])
        if sorted(r["id"] for r in data["rows"]) != sorted(SUITES[suite]):
            raise ValueError(f"{path} has duplicate, missing or unexpected prompts")
        for row in data["rows"]:
            groups.setdefault(row["id"], []).append(pair(row, width, suite))

    lines = [f"**{device[0]} · iOS {device[1]} · {device[2]} · {suite} · tree {width or 'auto'}**", "",
             "| Prompt | Mode | Valid pairs | Original tok/s | Volna tok/s | Decode gain | Original ms | Volna ms | Full request gain | Thermal / checks |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key in SUITES[suite]:
        values, issues, fair = zip(*groups[key])
        errors = sorted(set().union(*issues))
        mode = "Wide80" if key in TOOLS else "Flow"
        count = sum(not e for e in issues)
        timing = "— | — | withheld | — | — | withheld"
        if not errors:
            orig, fast, gain, ms1, ms2 = map(median, zip(*values))
            elapsed_gain = median(v[3] / v[4] for v in values)
            timing = f"{orig:.1f} | {fast:.1f} | {gain:.2f}× | {ms1:.0f} | {ms2:.0f} | {elapsed_gain:.2f}×"
        note = ", ".join(errors) or ("fair observed" if any(fair) else "nominal")
        lang = (key[:2] if key in TOOLS else key[-2:]).upper()
        label = "Prose" if key in TEXT else ("5 truck ETA requests" if "truck" in key else "4 stock checks")
        lines.append(f"| {label} · {lang} | {mode} | {count}/{len(values)} | {timing} | {note} |")
    lines += ["", "Medians across runs. Speedup uses paired decode rates after the first token. "
              "Elapsed time includes prompt processing. A failed pair withholds the whole prompt."]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    try:
        print(summarize(parser.parse_args().reports))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
