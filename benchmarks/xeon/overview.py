"""Read and aggregate the paired public Linux measurements without model files."""
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parent
LAB = {"text": "Prose", "code": "Code", "calls": "Tool calls", "familiar": "Familiar calls"}
TASKS = {"prose": "Prose", "python": "Python", "math": "Math", "json": "JSON",
         "table": "Tables", "calls": "Tool calls"}
WEIGHTS = {"original": "Stock", "heretic": "Heretic"}
LANGS = {"en": "English", "ru": "Russian"}
SIDES = ("original", "volna")


def require(test):
    if not test:
        raise ValueError("Inconsistent CPU benchmark evidence")


def read(filename):
    return json.loads((HERE / filename).read_bytes())


def lab_reports():
    reports = read("results.json")["runs"]
    require([r["variant"] for r in reports] == list(WEIGHTS))
    models = read("../../macbench/variants.json")["text"]
    checks = read("calls.json")["runs"]
    require(len(checks) == len(reports))
    for report, checked in zip(reports, checks):
        require(all(checked[k] == report[k] for k in ("run", "variant", "model_sha256")))
        for key, expected in (("calls", 84), ("familiar", 40)):
            for mode in ("original","wide80"):
                counts = checked["groups"][key][mode]
                require(counts["batches"] == report["groups"][key]["pairs"])
                require(counts["expected_calls"] == expected)
                require(counts["valid_batches"] == counts["batches"])
                require(counts["calls_in_valid_batches"] == expected)
        require(report["model_sha256"] == models["source" if report["variant"] == "original" else "target"])
        require(report["threads"] == 16 and "5412U" in report["cpu"])
        require(set(report["groups"]) == set(LAB))
        for key, g in report["groups"].items():
            require(g["pairs"] == g["matches"] == (8 if key == "familiar" else 16))
            require(g["mode"] == ("Wide80" if key in ("calls", "familiar") else "Tree 8"))
            require([r["first"] for r in g["rounds"]] == ["original","volna","original","volna"])
            require(isclose(g["speedup"], g["volna"]["decode_tps"] / g["original"]["decode_tps"]))
            for parts in (g["rounds"], list(g["languages"].values())):
                for k in ("tokens", "pairs", "matches", "eos"):
                    require(sum(r[k] for r in parts) == g[k])
                for side in SIDES:
                    seconds = sum((r["tokens"] - r["pairs"]) / r[side]["decode_tps"] for r in parts)
                    require(isclose((g["tokens"] - g["pairs"]) / seconds, g[side]["decode_tps"]))
                    for k in ("total_ms", "ttft_ms", "wall_ms"):
                        value = sum(r[side][k] * r["pairs"] for r in parts) / g["pairs"]
                        require(isclose(value, g[side][k]))
    return {r["variant"]: r["groups"] for r in reports}


def timing(rows):
    for r in rows:
        require(0 < r["ttft_ms"] < r["total_ms"] <= r["wall_ms"] and isfinite(r["wall_ms"]))
        require(isclose(r["decode_tps"], 1000 * (r["tokens"] - 1) / (r["total_ms"] - r["ttft_ms"]), rel_tol=1e-6))
    rate = 1000 * sum(r["tokens"] - 1 for r in rows) / sum(r["total_ms"] - r["ttft_ms"] for r in rows)
    return dict(decode_tps=rate, ttft_ms=mean(r["ttft_ms"] for r in rows),
                total_ms=mean(r["total_ms"] for r in rows), wall_ms=mean(r["wall_ms"] for r in rows),
                valid=sum(r["valid"] is True for r in rows) if rows[0]["valid"] is not None else None,
                eos=sum(r["stop"] == "eos" for r in rows))


def matrix_report(variant):
    raw = read(f"matrix-{variant}.json")
    require(raw["variant"] == variant and raw["threads"] == 16)
    require("5412U" in raw["cpu"])
    require(raw["sha256"]["model"] == read("../../macbench/variants.json")["text"][
        "source" if variant == "original" else "target"])
    require(raw["sha256"]["draft"] == "21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707")
    require(raw["sha256"]["engine"] == read("environment.json")["engine_sha256"])
    pairs = raw["pairs"]
    require(Counter(p["first"] for p in pairs) == {"original": 26, "volna": 26})
    require(Counter((p["lang"], p["category"]) for p in pairs) ==
            {(l, k): 6 if k == "prose" else 4 for k in TASKS for l in LANGS})
    require(len(set((p["category"], p["lang"], p["index"]) for p in pairs)) == len(pairs))
    by_lang = {l: {} for l in LANGS}
    for p in pairs:
        require(isinstance(p["match"], bool) and p["cap"] == (320 if p["category"] == "calls" else 192))
        for side in SIDES:
            r = p[side]
            require(re.fullmatch("[a-f0-9]{64}", r["signature"]))
            require(type(r["wide80"]) is bool and (not r["wide80"] or
                    (side == "volna" and p["category"] == "calls")))
            require(1 < r["tokens"] <= p["cap"] and r["stop"] in ("limit","eos"))
            require(r["stop"] != "limit" or r["tokens"] == p["cap"])
            require((r["valid"] is None) if p["category"] == "prose" else isinstance(r["valid"], bool))
        require(p["match"] == (p["original"]["signature"] == p["volna"]["signature"]))
        if p["match"]:
            require(all(p["original"][k] == p["volna"][k] for k in ("tokens", "stop", "valid")))
    for lang, groups in by_lang.items():
        for key in TASKS:
            rows = [p for p in pairs if p["category"] == key and p["lang"] == lang]
            a, b = [timing([r[s] for r in rows]) for s in SIDES]
            exact = sum(r["match"] for r in rows)
            groups[key] = dict(original=a, volna=b, pairs=len(rows), matches=exact,
                               wide80=sum(r["volna"]["wide80"] for r in rows),
                               speedup=b["decode_tps"]/a["decode_tps"] if exact == len(rows) else None)
    return by_lang


def repeat_counts(variant):
    def keys(p):
        return (p["lang"], p["category"], p["index"])
    raw = read(f"matrix-{variant}.json")
    repeat = read(f"repeat-{variant}.json")
    require(repeat["variant"] == variant and repeat["sha256"] == raw["sha256"])
    expected = {keys(p): p for p in raw["pairs"] if p["category"] == "prose" or not p["match"]}
    require(set(map(keys, repeat["pairs"])) == set(expected) and len(repeat["pairs"]) == len(expected))
    stable = {side: 0 for side in SIDES}
    differences = []
    for p in repeat["pairs"]:
        previous = expected[keys(p)]
        for side in SIDES:
            require(re.fullmatch("[a-f0-9]{64}", p[side]))
            stable[side] += previous[side]["signature"] == p[side]
        require(p["match"] == (p["original"] == p["volna"]))
        if p["match"]:
            require(p["first_difference"] is None)
        else:
            require(1 <= p["first_difference"] <= previous["cap"])
            differences.append((p["lang"], p["category"], p["index"], p["first_difference"]))
    return stable, differences
