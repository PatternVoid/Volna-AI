"""Verify one or more 16-thread CPU lab reports and print aggregate JSON.

Run with Python 3.9+ from the repository root.
python3 -I -B benchmarks/xeon/summarize.py stock.json heretic.json > summary.json
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wide import cpu_card, m4


# Digest of the first round's ordered [group, task ID, input token IDs] triples.
INPUTS = "ea8f75b468a58a2c409e71f659cce4ca77db51e4d81d11e84b25ea4bfaba065f"
ENGLISH = {"rain", "pack", "trees"}
SETTINGS = dict(action="lab", threads=16, draft_width=8, head4="1", vnni="1",
                shortlist=True, warmup_tokens=24, context=4096, ubatch=512,
                revision=m4.REVISION)


def prompts(block):
    return [[r["group"], r["id"], r["prompt_ids"]] for r in block["rows"]]


def validate(report, role):
    # Also checks exact prompt, token and stop agreement for each matched pair,
    # the declared target against variants.json, and CPU dispatch evidence.
    cpu_card.render(report)
    roles = ["greedy", "tree"] + (["linear4"] if role == "linear4" else [])
    if report["roles"] != roles or report["variant"] not in ("original", "heretic") or any(
            report[k] != v for k, v in SETTINGS.items()):
        raise ValueError("Unexpected variant or CPU settings")
    for group, modes in report["summary"].items():
        if any(item["timing_diagnostic"] for item in modes.values()):
            raise ValueError("Diagnostic timings cannot be published")
        if group in ("calls", "familiar") and modes[role]["mode"] != "Wide80":
            raise ValueError("Expected Wide80 on tool calls")
    runs = report["runs"]
    first = prompts(runs[0])
    if sha256(json.dumps(first, separators=(",", ":")).encode()).hexdigest() != INPUTS:
        raise ValueError("Unexpected task list or input tokens")
    reverse = first[::-1]
    orders = [first, reverse, first[7:] + first[:7], reverse[7:] + reverse[:7]]
    for index, block in enumerate(runs):
        rep, side = divmod(index, len(roles))
        sequence = roles[1:] + roles[:1] if len(roles) == 3 and rep >= 2 else roles
        if rep % 2:
            sequence = sequence[::-1]
        if block["rep"] != rep or block["role"] != sequence[side] or prompts(block) != orders[rep]:
            raise ValueError("Unexpected block or prompt order")
        for row in block["rows"]:
            if not (cpu_card.positive(row["wall_ms"]) and row["wall_ms"] >= row["total_ms"]
                    and isclose(row["decode_tps"], cpu_card.totals([row])[0])):
                raise ValueError("Inconsistent request timing")


def timing(rows):
    tps, total = cpu_card.totals(rows)
    return dict(decode_tps=tps, total_ms=total, ttft_ms=mean(r["ttft_ms"] for r in rows),
                wall_ms=mean(r["wall_ms"] for r in rows))


def compare(pairs):
    baseline, accelerated = zip(*pairs)
    a, b = timing(baseline), timing(accelerated)
    return dict(pairs=len(baseline), matches=len(baseline),
                tokens=sum(len(r["tokens"]) for r in baseline),
                eos=sum(r["stop"] == "eos" for r in baseline),
                original=a, volna=b, speedup=b["decode_tps"] / a["decode_tps"],
                total_speedup=a["total_ms"] / b["total_ms"], wall_speedup=a["wall_ms"] / b["wall_ms"])


def summarize(report, index, role="tree"):
    validate(report, role)
    groups = {}
    # Keep one accelerated worker per round, even when more than one ran Wide80.
    runs = [b for b in report["runs"] if b["role"] in ("greedy", role)]
    for key in cpu_card.GROUPS:
        mode = "Tree 8" if role == "tree" else "Linear 4"
        if key in ("calls", "familiar"):
            mode = "Wide80"
        rounds, pairs, languages = [], [], {}
        for i in range(4):
            blocks = runs[2*i:2*i+2]
            first = "original" if blocks[0]["role"] == "greedy" else "volna"
            a, b = blocks if first == "original" else reversed(blocks)
            batch = [(x, y) for x, y in zip(a["rows"], b["rows"]) if x["group"] == key]
            rounds.append(dict(round=i+1, first=first, **compare(batch)))
            pairs.extend(batch)
            for pair in batch:
                lang = "en" if pair[0]["id"] in ENGLISH else "ru"
                languages.setdefault(lang, []).append(pair)
        groups[key] = dict(mode=mode, **compare(pairs), rounds=rounds,
                           languages={lang: compare(part) for lang, part in languages.items()})
    return dict(run=index, variant=report["variant"], model_sha256=report["sha256"]["model"],
                cpu=report["cpu"]["model"], threads=report["threads"], groups=groups)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--linear4", action="store_true",
                        help="select the Linear 4 worker from a three-worker --linear4 lab report")
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    results = []
    for index, path in enumerate(args.reports, 1):
        try:
            summary = summarize(json.loads(path.read_bytes()), index, "linear4" if args.linear4 else "tree")
            if any(summary["groups"] == previous["groups"] for previous in results):
                raise ValueError("Duplicate measurements")
        except (OSError, KeyError, TypeError, IndexError, ValueError, ArithmeticError, RecursionError):
            parser.error(f"Report {index} is missing, duplicated or inconsistent with the CPU protocol")
        results.append(summary)
    print(json.dumps(dict(runs=results), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
