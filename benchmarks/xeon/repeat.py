"""Repeat the CPU prose test and any other mismatches. Save only fingerprints and positions."""
from argparse import ArgumentParser, Namespace
from itertools import zip_longest
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matrix_cpu as cpu


def repeat(cache, report):
    variant = report["variant"]
    model = "LFM3-1.7B-QAD-Q4_0.gguf" if variant == "original" else "heretic/text.gguf"
    cfg = Namespace(model=cache/model, engine=cache/"build-cpu-x86_64/build/volna-wide",
                    draft=cache/"LFM3-1.7B-DFlash2-Q4_0.gguf", context=4096, ubatch=512, threads=16)
    hashes = {k: cpu.weight_labels.fingerprint(getattr(cfg, k)) for k in ("model", "draft", "engine")}
    cpu.weight_labels.identify("text", hashes["model"], variant)
    if hashes != report["sha256"] or hashes["draft"] != cpu.DRAFT_SHA:
        raise ValueError("The worker or weights changed between runs")
    schedule = list(cpu.matrix.trial_list("text", False)) + list(cpu.matrix.trial_list("text", True))
    previous = {(p["category"], p["lang"], p["index"]): p for p in report["pairs"]}
    if set(previous) != {t[:3] for t in schedule}:
        raise ValueError("Expected the full bilingual test")
    trials = [t for t in reversed(schedule) if t[0] == "prose" or not previous[t[:3]]["match"]]
    with TemporaryDirectory() as tmp:
        ids = Path(tmp)/"draft.ids"
        ids.write_bytes(cpu.vocab.select((cache/cpu.FREQ).read_bytes()))
        os.environ.update(OMP_PROC_BIND="close", OMP_PLACES="cores", VOLNA_DRAFT_IDS=str(ids),
                          VOLNA_CPU_HEAD4="1", VOLNA_CPU_VNNI="1")
        fast = cpu.block(cfg, trials, True)
        base = cpu.block(cfg, trials, False)
    records = []
    for task, (a, ar), (b, br) in zip(trials, base, fast):
        if a[0] != b[0]:
            raise ValueError("The input tokens differ")
        first = next((i for i, (u, v) in enumerate(zip_longest(a[1], b[1]), 1) if u != v), None)
        records.append(dict(category=task[0], lang=task[1], index=task[2], first_difference=first,
                            match=a == b, original=ar["signature"], volna=br["signature"]))
    return dict(variant=variant, sha256=hashes, pairs=records)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    result = repeat(args.cache.resolve(), json.loads(args.report.read_bytes()))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
