"""Local RU/EN workload matrix. No uploads, tool execution or generated code execution."""
from argparse import ArgumentParser
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"benchmarks"))
from macbench import machine, measure, profiles, schema
from public_cli import tools
from wide import app, gpu, writing
from tasks import TASKS

CACHE = tools.CACHE


def ready():
    for attempt in range(13):
        sample = machine.sample(CACHE)
        if not sample["thermal"]:
            return sample
        if attempt < 12:
            time.sleep(5)
    if sample["thermal"] >= 2:
        raise RuntimeError("Thermal pressure is too high to continue.")
    return sample


def worker(stack, family, mode, is_tool, chip):
    cfg = profiles.configure(CACHE, "greedy" if is_tool else mode, family)
    cfg.model = cfg.model.resolve(strict=True)
    if cfg.draft:
        cfg.draft = cfg.draft.resolve(strict=True)
    log = stack.enter_context(TemporaryFile())
    metal = "wide" if mode == "wide80" else "off"
    with measure.settings(cfg.tuning):
        generate = stack.enter_context(app.worker(cfg, metal=metal, log=log))
    kernels = set()

    def ask(prompt, cap):
        if is_tool:
            return tools.request(generate, prompt, mode)
        r = generate(prompt, 80 if cfg.tree else 1, cap, mode="text", tree=cfg.tree,
                     draft_width=8, tree_cost_ratio=1.34)
        kernels.update(f"tree{p['width']}" for p in r["passes"] if p["source"] == "tree")
        if cap == measure.CAP:
            measure.inspect(r, cfg, log)
        return dict(tokens=len(r["tokens"]), stop=r["stop"], prompt_tokens=len(r["prompt_ids"]),
                    signature=measure.signature(r), ttft_ms=r["ttft_ms"], wall_ms=r["wall_ms"],
                    decode_ms=r["total_ms"]-r["ttft_ms"], passes=len(r["passes"]), answer=r["text"])

    def evidence():
        if not is_tool:
            return measure.metal_proof(log, cfg, chip, kernels)
        info = gpu.inspect_log(os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0))
        if not (info["gpu_verified"] and info["metal_log"] and info["gpu"] == chip
                and not info["dflash"] and ("wide80" in info["kernels"] if mode == "wide80" else not info["kernels"])):
            raise RuntimeError("Could not verify the selected tool worker.")
        return info

    if is_tool:
        generate(next(tools.cases())["prompt"], tools.MODES[mode], 81, mode="tools", tree=False)
    else:
        for size in (32, 96):
            ask(measure.WARM, size)
    return ask, evidence


def trial_list(family, is_tool):
    if is_tool:
        for rep, task, order in tools.schedule(list(tools.cases())):
            yield "calls", task["lang"], task["name"]+"_"+str(rep), order[0].endswith("wide80"), task
        return
    for i in range(max(map(len, TASKS.values()))):
        for j, category in enumerate(list(TASKS)[::1 if i % 2 == 0 else -1]):
            if i >= len(TASKS[category]):
                continue
            for k in range(2):
                idx = (i+j+k) % 2
                prompt = writing.render(family, TASKS[category][i][idx], "auto")
                yield category, ("ru", "en")[idx], i, bool((i+idx+j) % 2), prompt


def run(path, family, variant, hw, is_tool):
    mode = "wide80" if is_tool else ("spark" if family == "omni" else "flow")
    data = dict(hardware=hw, family=family, variant=variant, mode=mode,
                start=datetime.now(timezone.utc).isoformat(), power=[machine.supply()],
                cap=tools.CAP if is_tool else measure.CAP, pairs=[], status="running")

    def save():
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        temp.replace(path)

    if path.exists():
        raise FileExistsError(path)
    with ExitStack() as stack:
        workers = {m: worker(stack, family, m, is_tool, hw["chip"]) for m in ("greedy", mode)}
        for n, (cat, lang, index, reverse, prompt) in enumerate(trial_list(family, is_tool)):
            if n and n % 12 == 0:
                time.sleep(8)
            order = list(workers)[::-1 if reverse else 1]
            pair = dict(category=cat, lang=lang, index=index, order=order, rows={})
            for m in order:
                before = ready()
                r = workers[m][0](prompt, data["cap"])
                r.update(before=before, after=machine.sample(CACHE))
                if cat == "prose":
                    r.pop("answer")
                pair["rows"][m] = r
            a, b = pair["rows"]["greedy"], pair["rows"][mode]
            pair["match"] = a["signature"] == b["signature"]
            data["pairs"].append(pair)
            save()
            print(f"{family} {variant} {cat} {lang} {index} · {measure.rate([a])} → {measure.rate([b])}"
                  f" · exact={pair['match']} · {b['after']['temp']} °C", flush=True)
        data["proof"] = {m: w[1]() for m, w in workers.items()}
    data["power"].append(machine.supply())
    data["status"] = "done"
    data["end"] = datetime.now(timezone.utc).isoformat()
    save()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new local report directory")
    parser.add_argument("--model", choices=("all", *schema.MODELS), default="all")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--heretic", dest="variant", action="store_const", const="heretic")
    variants.add_argument("--variant", choices=("original", "heretic", "both"), default="original")
    parser.add_argument("--weights", type=Path, help="directory of local Heretic weights")
    parser.add_argument("--suite", choices=("all", "calls", "writing"), default="all")
    args = parser.parse_args()
    args.variant = args.variant or "original"
    os.umask(0o077)
    hw = machine.hardware()
    args.output.mkdir(parents=True, exist_ok=False)
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE/"benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for i, family in enumerate(schema.MODELS):
            if args.model not in ("all", family):
                continue
            for variant in ("original", "heretic")[::1 if i % 2 == 0 else -1]:
                if args.variant not in ("both", variant):
                    continue
                weights = profiles.weight_directory(family, args.weights)
                subprocess.run(["/bin/bash", ROOT/"macbench/install.sh", CACHE, family, variant,
                                weights], cwd=ROOT, check=True)
                profiles.verify_links(CACHE, family, variant, weights)
                for suite in ("calls", "writing"):
                    if args.suite in ("all", suite):
                        run(args.output/f"{family}-{variant}-{suite}.json", family, variant, hw, suite == "calls")
                        time.sleep(5)


if __name__ == "__main__":
    main()
