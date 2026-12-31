"""Render a public Markdown table from a completed portable.py CPU report."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from . import weight_labels
else:
    import weight_labels

GROUPS = {"text": "Text", "code": "Code", "calls": "Tool calls", "familiar": "Familiar tool calls"}
ROLES = {"greedy": "Original", "tree": "Tree", "linear": "Linear 8", "linear4": "Linear 4"}
TREES = {0: "Adaptive tree (8/15)", 8: "Tree 8", 15: "Tree 15"}
# Only literal product families and narrowly defined SKU formats. No arbitrary
# suffixes, processor aliases, host identifiers or Markdown from the report.
MODEL = re.compile(
    r"(?:Intel(?:\(R\))? Xeon(?:\(R\))? (?:Gold |Silver |Bronze |Platinum |CPU E[357]-|w-)?"
    r"[0-9]{4,5}[A-Z]{0,2}(?: v[1-6])?"
    r"|(?:[1-9][0-9]th Gen )?Intel(?:\(R\))? Core(?:\(TM\))? (?:i[3579]-|Ultra [579] )[0-9]{3,5}(?:G[1-9]|[A-Z]{0,2})"
    r"|AMD (?:EPYC |Ryzen (?:[3579] |Threadripper )(?:PRO )?)[0-9]{2}[0-9A-Z][0-9][A-Z0-9]{0,3})"
    r"(?: [1-9][0-9]{0,2}-Core Processor|(?: CPU)? @ [0-9]\.[0-9]{2}GHz)?"
)


def require(ok):
    if not ok:
        raise ValueError("Invalid or ineligible CPU report")


def positive(value):
    return type(value) in (int, float) and 0 < value < 1e12


def totals(rows):
    total = sum(r["total_ms"] for r in rows)
    seconds = sum(r["total_ms"] - r["ttft_ms"] for r in rows) / 1000
    return sum(len(r["tokens"]) - 1 for r in rows) / seconds, total / len(rows)


def render(report):
    cpu, threads, width = report["cpu"], report["threads"], report["draft_width"]
    vnni = report.get("vnni", "0")
    require(report["status"] == "complete" and report["backend"] == "cpu"
            and cpu["system"] == "Linux" and cpu["machine"] in ("x86_64", "amd64")
            and report["mode_verified"] is True and report["timing_diagnostic"] is False
            and report["diagnostic"] is False and report["action"] in ("check", "lab")
            and vnni in ("0", "1") and report["head4"] in ("0", "1") and type(report["shortlist"]) is bool)
    require(MODEL.fullmatch(cpu["model"]) and type(threads) is type(cpu["threads"]) is int
            and threads == cpu["threads"] and 1 <= threads <= 4096 and type(width) is int and width in TREES)
    roles = report["roles"]
    require(roles == [key for key in ROLES if key in roles] and roles[:2] == ["greedy", "tree"])
    rounds = 4 if report["action"] == "lab" else 1
    counts = dict(text=4, code=4, calls=4, familiar=2) if rounds == 4 else dict(text=4, code=4, familiar=1)
    require(set(report["summary"]) == set(counts))
    observed, answers, batches = set(), {}, defaultdict(list)
    for run in report["runs"]:
        rep, role = run["rep"], run["role"]
        require(type(rep) is int and 0 <= rep < rounds and role in roles and (rep, role) not in observed)
        observed.add((rep, role))
        require(run["mode_verified"] is True and not run["gpu"] and run["gpu_layers"] == 0
                and run["metal_log"] is False and run["dflash"] is (role != "greedy"))
        require(run["shortlist_verified"] is (role != "greedy" and report["shortlist"])
                and run["head4_verified"] is (role != "greedy" and report["head4"] == "1")
                and run.get("vnni_verified", False) is (role != "greedy" and vnni == "1"))
        require(Counter(r["group"] for r in run["rows"]) == counts)
        for row in run["rows"]:
            group = row["group"]
            tools = group in ("calls", "familiar")
            tree = role == "tree" and not tools
            draft = 0 if tools or role == "greedy" else {"tree": width, "linear": 8, "linear4": 4}[role]
            require(row["mode"] == ("tools" if tools else group) and row["tree"] is tree
                    and row["draft_width"] == draft and row["replays"] == 0
                    and row["role"] == role and row["rep"] == rep)
            tokens = row["tokens"]
            require(type(tokens) is list and type(row["prompt_ids"]) is list and row["prompt_ids"]
                    and all(type(n) is int and 0 <= n < 128000 for n in tokens + row["prompt_ids"])
                    and row["cap"] == (320 if tools else 128)
                    and 2 <= len(tokens) <= row["cap"] and 124900 not in tokens[:-1]
                    and row["stop"] == ("eos" if tokens[-1] == 124900 else "limit")
                    and (row["stop"] == "eos" or len(tokens) == row["cap"]))
            require(positive(row["ttft_ms"]) and positive(row["total_ms"]) and row["ttft_ms"] < row["total_ms"])
            paired = answers.setdefault((rep, row["id"]), {})
            require(role not in paired)
            paired[role] = (group, row["prompt_ids"], tokens, row["stop"])
            steps = row["passes"]
            require(sum(p["emitted"] for p in steps) == len(tokens) - 1)
            expected = "greedy" if role == "greedy" else "schema" if tools else "tree" if tree else "dflash"
            allowed = {"greedy", expected} if tools or role == "greedy" else {"greedy", "lookup", "dflash", expected}
            require(any(p["source"] == expected and (expected != "schema" or p["width"] == 80) for p in steps))
            remaining = row["cap"] - 1
            for p in steps:
                n = p["width"]
                require(p["source"] in allowed and type(n) is int and type(p["emitted"]) is int
                        and 1 <= p["emitted"] <= n <= min(80, remaining) and (p["source"] != "greedy" or n == 1)
                        and (p["source"] != "tree" or n in ((8,) if width == 8 else (8, 15)))
                        and (p["source"] != "tree" or width != 15 or remaining < 15 or n == 15)
                        and (p["source"] != "dflash" or n <= (8 if tree else draft)))
                remaining -= p["emitted"]
            batches[group, role].append(row)
    require(len(observed) == rounds * len(roles))
    for paired in answers.values():
        require(set(paired) == set(roles) and all(a == paired["greedy"] for a in paired.values()))

    weights = weight_labels.card_label(report, "text")
    result = [f"## LFM3-1.7B · Linux x86-64 CPU · {weights}", "", f"{cpu['model']} · {threads} threads", "",
              "| Group | Mode | Passes | Matches Original | Decode (tok/s) | Mean total (ms) |",
              "|---|---|---:|---:|---:|---:|"]
    combined = False
    for group in counts:
        summary = report["summary"][group]
        require(set(summary) == set(roles))
        pooled = defaultdict(list)
        for role in roles:
            item, rows = summary[role], batches[group, role]
            require(type(item["timing_diagnostic"]) is bool and item["differences"] == []
                    and type(item["match_greedy"]) is type(item["requests"]) is int
                    and item["match_greedy"] == item["requests"] == len(rows))
            for key, value in zip(("decode_tps", "mean_total_ms"), totals(rows)):
                require(positive(item[key]) and math.isclose(item[key], value, rel_tol=1e-9))
            # Older reports marked schema-only runs as diagnostic simply
            # because the draft was bypassed. These rows are checked above.
            wide = group in ("calls", "familiar") and role != "greedy"
            legacy_wide = wide and "mode" not in item and (report["shortlist"] or report["head4"] == "1")
            if item["timing_diagnostic"] and not legacy_wide:
                continue
            label = TREES[width] if role == "tree" else ROLES[role]
            if role != "greedy":
                if wide:
                    require(item.get("mode", "Wide80") == "Wide80")
                    label = "Wide80"
                else:
                    label += " + VNNI" if vnni == "1" else ""
                    label += " + HEAD4" if report["head4"] == "1" else ""
                    label += " + shortlist" if report["shortlist"] else ""
            if label == "Wide80" and pooled[label]:
                combined = True
            pooled[label].extend(rows)
        for label, rows in pooled.items():
            tps, ms = totals(rows)
            passes = sum(len(r["passes"]) for r in rows)
            result.append(f"| {GROUPS[group]} | {label} | {passes} | {len(rows)}/{len(rows)} | {tps:.2f} | {ms:.1f} |")
    workers = ("Wide80 pools tool runs across worker configurations." if combined else
               "Wide80 uses one accelerated worker configuration in this run.")
    result.extend(["", "Decode excludes the first token. Mean total includes prefill. "
                   f"{workers} These timings reflect the worker settings. "
                   "No draft proposals were used for tool calls."])
    return "\n".join(result)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    try:
        card = render(json.loads(args.report.read_text(encoding="utf-8")))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError, RecursionError):
        print("Cannot publish this CPU report. Check its format, matches and diagnostic flags.", file=sys.stderr)
        return 1
    print(card)
    return 0


if __name__ == "__main__":
    sys.exit(main())
