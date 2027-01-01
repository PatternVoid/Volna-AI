"""Prepare a fixed-format aggregate from a successfully verified CPU comparison."""
import argparse
import http.client
import json
import os
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wide import cpu_card
from macbench import portable_reports as wire, schema, share


def summary(report):
    # The existing CPU verifier checks the model hash, worker modes, prompts,
    # output IDs, stop reasons, repetitions, timing totals and kernel flags.
    cpu_card.render(report)
    rows = []
    for group in cpu_card.GROUPS:
        if group not in report["summary"]:
            continue
        row = {"id":group, "n": report["summary"][group]["greedy"]["requests"]}
        for key, role in (("a", "greedy"), ("b", "tree")):
            stats = report["summary"][group][role]
            if stats["timing_diagnostic"] and group in ("text", "code"):
                raise ValueError("Diagnostic measurements")
            samples = [r for run in report["runs"] if run["role"] == role
                       for r in run["rows"] if r["group"] == group]
            # This is engine wall time, including prefill, excluding worker IPC.
            row[key] = [sum(len(s["tokens"]) - 1 for s in samples),
                        round(1000 * sum(s["total_ms"] - s["ttft_ms"] for s in samples)),
                        round(1000 * sum(s["total_ms"] for s in samples))]
        rows.append(row)
    data = dict(protocol=wire.LINUX, platform="linux-x86_64", device=report["cpu"]["model"],
                threads=report["threads"], variant=report["variant"], suite=report["action"],
                tree=report["draft_width"], shortlist=report["shortlist"], head4=report["head4"] == "1",
                vnni=report.get("vnni") == "1", rows=rows)
    wire.validate_linux(data)
    return data


def load(path):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate key")
        return data
    with path.open("rb") as source:
        raw = source.read(8193)
    if len(raw) > 8192:
        raise ValueError("Large report")
    data = json.loads(raw.decode("ascii"), object_pairs_hook=unique)
    wire.validate_linux(data)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", type=Path)
    group.add_argument("--send", type=Path)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args(argv)
    if args.send and args.local:
        parser.error("Choose either --send or --local")
    os.umask(0o077)
    try:
        if args.send:
            dest = args.send
            data = load(dest)
        else:
            data = summary(json.loads(args.report.read_bytes()))
            dest = args.report.with_suffix(".share.json")
            with dest.open("xb") as output:
                output.write(schema.canonical(data))
            print("Linux summary ·", dest)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
        print("No upload. The CPU report could not be verified or the summary could not be saved.", file=sys.stderr)
        return int(bool(args.send))
    if args.local:
        print("Local only. No summary sent.")
        return 0
    try:
        key, created = share.upload_linux(data)
    except (OSError, http.client.HTTPException, ValueError):
        print("Delivery was not confirmed. The result stays on disk. Retry with bash Ubuntu.command --send FILE.share.json",
              file=sys.stderr)
        return int(bool(args.send))
    print("Summary received." if created else "Summary already received.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
