"""Check six pinned Russian CPU tasks offline. No tool calls are executed."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from summarize import validate
from public_cli.tools import check_calls
from wide import m4


def default_prompts():
    cache = (Path.home() / "Library/Application Support/Volna" if sys.platform == "darwin"
             else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "volna")
    return Path(os.environ.get("VOLNA_CACHE") or cache) / f"lab-{m4.REVISION}-prompts.json"


def expected(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != m4.HASHES["prompts.json"]:
        raise ValueError("Wrong prompt set")
    tasks = {}
    for key, case in json.loads(data).items():
        if case["group"] not in ("calls", "familiar"):
            continue
        fn = case["tools"][0]["function"]
        fields = fn["parameters"]["required"]
        question = case["prompt"].split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        ids = re.findall(r"\b[A-Z]{1,3}[0-9]{2}\b", question)
        # In these six prompts, each tuple has one short object ID, one
        # longer location ID and optionally a batch ID. This also handles
        # the task that lists the location before the object.
        inputs = []
        width = len(fields)
        for start in range(0, len(ids), width):
            values = sorted(ids[start:start+width], key=len)
            if [len(v) for v in values] != list(range(3, 3+width)):
                raise ValueError("Unexpected identifier layout")
            inputs.append(dict(zip(fields, values)))
        tasks[key] = dict(name=fn["name"], inputs=inputs)
    return tasks


def check(report, tasks, index):
    validate(report, "tree")
    groups = {}
    for group in ("calls", "familiar"):
        modes = groups[group] = {}
        for role, mode in (("greedy", "original"), ("tree", "wide80")):
            rows = [r for block in report["runs"] if block["role"] == role
                    for r in block["rows"] if r["group"] == group]
            score = modes[mode] = dict(batches=len(rows), valid_batches=0,
                                       expected_calls=0, calls_in_valid_batches=0)
            for row in rows:
                task = tasks[row["id"]]
                score["expected_calls"] += len(task["inputs"])
                _, valid, n = check_calls(row["text"], task)
                if row["stop"] == "eos" and valid:
                    score["valid_batches"] += 1
                    score["calls_in_valid_batches"] += n
    return dict(run=index, variant=report["variant"], model_sha256=report["sha256"]["model"],
                groups=groups)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=default_prompts(),
                        help="pinned prompts.json, defaults to the Volna cache")
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        tasks = expected(args.prompts)
    except (ValueError, OSError):
        parser.error("Supply the original pinned task file with --prompts")
    runs = []
    for i, path in enumerate(args.reports, 1):
        try:
            runs.append(check(json.loads(path.read_bytes()), tasks, i))
        except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError, RecursionError):
            parser.error(f"Report {i} is missing or inconsistent with the CPU protocol")
    print(json.dumps(dict(runs=runs), indent=2))
    return int(any(s["valid_batches"] != s["batches"] for run in runs
                   for modes in run["groups"].values() for s in modes.values()))


if __name__ == "__main__":
    sys.exit(main())
