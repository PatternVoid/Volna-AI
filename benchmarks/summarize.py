"""Check a local matrix run and export paired timings without generated text."""
from argparse import ArgumentParser
import csv
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import matrix
import tasks
from macbench import measure, schema
from public_cli import tools
from wide import gpu


KEY = ("family", "variant", "category", "lang", "mode")
SIDES = ("original_", "")
HASH = re.compile("[0-9a-f]{64}")
SUITES = ("writing", "calls")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(n, low, high):
    return type(n) is int and low <= n <= high


def finite(n):
    return type(n) in (int, float) and math.isfinite(n)


def flag(value):
    return None if value is None else int(value)


def peak(values):
    return max((v for v in values if v is not None), default=None)


def evidence(proof, mode, chip):
    tree = mode in ("flow", "spark")
    kernels = set(proof["kernels"])
    require(proof["gpu"] == chip and proof["gpu_verified"] is True and proof["metal_log"] is True
            and integer(proof["gpu_layers"], 1, 65536) and proof["gpu_layers"] == proof["total_layers"]
            and proof["dflash"] is tree, "Missing Metal evidence")
    if tree:
        allowed = {"tree8", "tree15"} if mode == "spark" else {"tree8"}
        require("tree8" in kernels and kernels <= allowed and proof["feature_transport"] == "device",
                "Missing tree evidence")
    elif mode == "wide80":
        require("wide80" in kernels and kernels <= set(gpu.KERNELS), "Missing Wide80 evidence")
    else:
        require(not kernels, "Original used an unexpected kernel")


def sample(s):
    temp, thermal, low = s["temp"], s["thermal"], s["low"]
    require(integer(s["channels"], 0, 65536) and (temp is None) == (s["channels"] == 0)
            and (temp is None or (finite(temp) and 12 <= temp < 125))
            and (thermal is None or integer(thermal, 0, 3))
            and (low is None or type(low) is bool), "Invalid sensor sample")
    return temp, thermal, flag(low)


def check_tools(row, original, case):
    require(HASH.fullmatch(row["inputs"]) and type(row["valid"]) is bool
            and type(row["syntax"]) is bool and type(row["wide80"]) is bool
            and integer(row["calls"], 0, tools.CAP)
            and (not row["valid"] or (row["syntax"] and row["stop"] == "eos"
                                      and row["calls"] == len(case["inputs"]))), "Invalid tool result")
    stats = row["by_source"]
    require(set(stats) <= ({"greedy"} if original else {"schema", "greedy"})
            and sum(s["passes"] for s in stats.values()) == row["passes"]
            and sum(s["emitted"] for s in stats.values()) == row["tokens"] - 1
            and (not original or row["proposals"] == 0), "Inconsistent tool passes")
    for item in stats.values():
        widths = item["widths"]
        require(all(re.fullmatch(r"[1-9][0-9]?", key) and int(key) <= 80
                    and integer(n, 1, tools.CAP) for key, n in widths.items())
                and sum(widths.values()) == item["passes"], "Invalid tool widths")
    used = "80" in stats.get("schema", {}).get("widths", {})
    require(row["wide80"] is used, "Inconsistent Wide80 marker")
    return row["valid"], used


def extract(row, category, index, original, case):
    """Return only allowlisted columns. Never copy input dictionaries to CSV."""
    cap = tools.CAP if category == "calls" else measure.CAP
    count, stop = row["tokens"], row["stop"]
    require(integer(count, 2, cap) and integer(row["prompt_tokens"], 1, 4096)
            and (stop == "eos" or (stop == "limit" and count == cap))
            and integer(row["passes"], 1, count-1) and (not original or row["passes"] == count-1)
            and HASH.fullmatch(row["signature"]), "Invalid token or pass count, stop or digest")
    times = [row[k] for k in ("ttft_ms", "decode_ms", "wall_ms")]
    require(all(finite(t) and 0 < t <= 3600000 for t in times)
            and times[0]+times[1] <= times[2]+1e-6, "Inconsistent timing")
    if category == "calls":
        valid, wide = check_tools(row, original, case)
    else:
        wide = None
        if category != "prose":
            require(type(row["answer"]) is str, "Missing answer")
        valid = tasks.check(category, index, row.get("answer"), stop)
    fields = ("signature", "stop", "prompt_tokens", "tokens", "decode_ms", "wall_ms", "ttft_ms", "passes")
    record = {k: row[k] for k in fields}
    record.update(valid=flag(valid), wide80=flag(wide))
    for when in ("before", "after"):
        temp, thermal, low = sample(row[when])
        record[when+"_c"] = temp
        record[when+"_thermal"] = thermal
        record[when+"_low_power"] = low
    return record


def pairs_for(data, family, variant, suite):
    calls = suite == "calls"
    mode = "wide80" if calls else ("spark" if family == "omni" else "flow")
    roles = ["greedy", mode]
    require(data["status"] == "done" and data["family"] == family and data["variant"] == variant
            and data["mode"] == mode and data["cap"] == (tools.CAP if calls else measure.CAP),
            "Wrong or incomplete run")
    hw = data["hardware"]
    require(schema.CHIP.fullmatch(hw["chip"]) and hw["device"] in schema.DEVICES
            and integer(hw["ram_gb"], 1, 4096) and integer(hw["macos"], 11, 99)
            and (hw["gpu_cores"] is None or integer(hw["gpu_cores"], 1, 1024)), "Invalid hardware")
    require(set(data["proof"]) == set(roles), "Missing worker proof")
    for role in roles:
        evidence(data["proof"][role], role, hw["chip"])
    supply = data["power"]
    require(type(supply) is list and len(supply) == 2 and all(p in ("ac", "battery", "unknown") for p in supply),
            "Invalid power samples")
    power = supply[0] if supply[0] == supply[1] else "mixed"
    trials = list(matrix.trial_list(family, calls))
    require(len(data["pairs"]) == len(trials), "Incomplete trial set")
    out = []
    for pair, (cat, lang, index, reverse, case) in zip(data["pairs"], trials):
        order = roles[::-1] if reverse else roles
        require((pair["category"], pair["lang"], pair["index"]) == (cat, lang, index)
                and type(pair["index"]) is type(index) and pair["order"] == order
                and set(pair["rows"]) == set(roles), "Invalid trial or worker order")
        a, b = (pair["rows"][role] for role in roles)
        original = extract(a, cat, index, True, case)
        accelerated = extract(b, cat, index, False, case)
        require(a["prompt_tokens"] == b["prompt_tokens"] and (not calls or a["inputs"] == b["inputs"]),
                "Workers received different inputs")
        match = a["signature"] == b["signature"]
        require(pair["match"] is match, "Recorded match contradicts signatures")
        if match:
            require(all(a.get(k) == b.get(k) for k in ("tokens", "stop", "answer", "syntax", "calls"))
                    and original["valid"] == accelerated["valid"], "Conflicting data for identical signatures")
        result = dict(family=family, variant=variant, category=cat, lang=lang, mode=mode, index=index,
                      first=mode if reverse else "original", match=int(match))
        result.update({"original_"+key: value for key, value in original.items()})
        result.update(accelerated)
        result["power"] = power
        out.append(result)
    return out


def unique(items):
    result = dict(items)
    require(len(result) == len(items), "Duplicate measurement field")
    return result


def load(directory):
    files = {p.name for p in directory.iterdir() if p.suffix == ".json"}
    require(files and not any(directory.glob("*.part")), "No results or unfinished files")
    rows, device, selected = [], None, set()
    for family in schema.MODELS:
        for variant in schema.VARIANTS:
            for suite in SUITES:
                name = f"{family}-{variant}-{suite}.json"
                if name not in files:
                    continue
                files.remove(name)
                selected.add((family, variant, suite))
                try:
                    data = json.loads((directory/name).read_text(encoding="utf-8"), object_pairs_hook=unique)
                    if device is None:
                        device = data["hardware"]
                    require(device == data["hardware"], "Different devices in one comparison")
                    rows.extend(pairs_for(data, family, variant, suite))
                except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
                    raise ValueError(f"{name} · invalid or incomplete measurement ({exc})") from exc
    require(not files, "Unexpected JSON filename")
    # Runs can select one model, variant or suite. Require every observed combination.
    require(len(selected) == math.prod(len(set(col)) for col in zip(*selected)), "Missing comparison files")
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in KEY), []).append(row)
    results = []
    for key, group in groups.items():
        result = dict(zip(KEY, key))
        n = len(group)
        matches = sum(r["match"] for r in group)
        result.update(n=n, matches=matches)

        def values(field, prefix):
            return [r[prefix+field] for r in group]

        def samples(field, sides=SIDES):
            return [v for p in sides for w in ("before_", "after_") for v in values(w+field, p)]

        for p in SIDES:
            checks = values("valid", p)
            result[p+"valid"] = None if checks[0] is None else sum(checks)
        for p in SIDES:
            result[p+"completed"] = values("stop", p).count("eos")
        for p in SIDES:
            result[p+"tokens"] = sum(values("tokens", p))
        for p in SIDES:
            result[p+"tps"] = 1000*(result[p+"tokens"] - n)/math.fsum(values("decode_ms", p))
        result["speedup"] = result["tps"]/result["original_tps"] if matches == n else None
        for field in ("wall_ms", "ttft_ms"):
            for p in SIDES:
                result[p+field] = math.fsum(values(field, p))/n
        for p in SIDES:
            result[p+"peak_c"] = peak(samples("c", (p,)))
        result["thermal_max"] = peak(samples("thermal"))
        for p in SIDES:
            result[p+"passes"] = sum(values("passes", p))
        result["wide80"] = sum(values("wide80", "")) if result["category"] == "calls" else None
        result["power"] = group[0]["power"]
        result["low_power"] = peak(samples("low_power"))
        for field, name in (("c", "temperatures"), ("thermal", "thermal"), ("low_power", "low_power")):
            result["missing_"+name] = samples(field).count(None)
        results.append(result)
    return results


def export(source, output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    pairs = load(source)
    totals = summarize(pairs)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, rows in (("pairs", pairs), ("summary", totals)):
        with (output/(name+".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(pairs)} pairs · {len(totals)} groups · {sum(r['match'] for r in pairs)} exact matches")
    if any(r["speedup"] is None for r in totals):
        print("Warning · token mismatches. Affected groups have no speedup ratio.")
    if any(r["power"] != "ac" or r["low_power"] or r["thermal_max"] for r in totals):
        print("Warning · power or thermal conditions may affect comparisons. Check summary.csv.")
    if any(r["missing_"+k] for r in totals for k in ("temperatures", "low_power", "thermal")):
        print("Warning · some telemetry is unavailable. Peaks use observed samples only.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        export(args.input_dir, args.output_dir)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot export matrix · {exc}\n")


if __name__ == "__main__":
    main()
