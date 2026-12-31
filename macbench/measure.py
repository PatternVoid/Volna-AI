"""Paired public LFM3 text benchmark. No model downloads or network in this module."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from statistics import mean
from tempfile import TemporaryFile
import time

from experiments.stride.corpus import PROSE
from wide import app, gpu, heretic_chat, m4, writing
from . import machine, profiles, schema
from .profiles import configure

CAP = 192
WARM = "Explain the seasons in plain language for a science class. Use at least 150 words."


def schedule(suite, family="text"):
    modes = schema.modes(family)
    cases = [(lang, i, writing.render(family, PROSE[lang][i], "auto"))
             for i in range(2 if suite == "quick" else 6) for lang in ("ru","en")]
    for mode in modes:
        yield mode, cases
    if suite == "standard":
        for mode in reversed(modes):
            yield mode, cases[::-1]


@contextmanager
def settings(env):
    previous = {k:v for k,v in os.environ.items() if k.startswith("VOLNA_")}
    try:
        for name in previous:
            os.environ.pop(name)
        os.environ.update(env)
        yield
    finally:
        for name in env:
            os.environ.pop(name,None)
        os.environ.update(previous)


def signature(row):
    # Never save generated text or raw IDs, even in detailed local output.
    sig = [row["prompt_ids"], row["tokens"], row["stop"]]
    return sha256(json.dumps(sig,separators=(",",":")).encode()).hexdigest()


def check_replay(row, log):
    # A close decision may use just one position. Multi-row dispatch is
    # mandatory only if the worker actually reported replay batches.
    stats = row.get("close")
    if (not isinstance(stats, dict)
            or any(type(stats.get(k)) is not int or stats[k] < 0
                   for k in ("checks", "changes", "batches", "vectors"))
            or not stats["changes"] <= stats["checks"] < len(row["tokens"])
            or not 2 * stats["batches"] <= stats["vectors"] <= 16 * stats["batches"]
            or (stats["batches"] and not stats["checks"])
            or type(stats.get("ms")) not in (int, float)
            or not 0 <= stats["ms"] <= row["total_ms"]):
        raise ValueError("Missing or inconsistent Omni prefix replay counters.")
    if stats["batches"]:
        raw = os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0)
        if b"VOLNA_RECHECK vectors" not in raw.splitlines():
            raise RuntimeError("Could not confirm batched Omni prefix replay on Metal.")


def inspect(row, cfg, log):
    ids = row["tokens"]
    row["cap"] = CAP
    row["role"] = "tree8" if cfg.tree else "greedy"
    m4.validate(ids,row,CAP)
    if (row["stop"] != ("eos" if ids[-1] == m4.EOS else "limit") or not row["prompt_ids"]
            or row["replays"] or row.get("direct_retry") or row["tree"] is not cfg.tree):
        raise ValueError("Unexpected replay, stop or model path.")
    if cfg.tree:
        stats = m4.block_stats([row],True).get("tree",{})
        if (not m4.tree_passes_match(row,8,guard=cfg.adaptive,adaptive=cfg.adaptive,spark_mix=cfg.spark_mix)
                or stats.get("invalid_passes",1) or not stats["branching_passes"]
                or (cfg.adaptive and row["adaptive_cost"] != float(cfg.tuning["VOLNA_ADAPT_COST"]))):
            raise ValueError("Tree verification did not run.")
        if cfg.adaptive and cfg.tuning.get("VOLNA_RECHECK") == "1":
            check_replay(row, log)
        heretic_chat.check_kernels(cfg,row,{f"tree{width}" for width in stats["widths"]},log)
    elif row["draft_width"] != 0 or any(p["source"] != "greedy" for p in row["passes"]):
        raise ValueError("Baseline used a draft.")


def metal_proof(log, cfg, chip, kernels):
    raw = os.pread(log.fileno(),os.fstat(log.fileno()).st_size,0)
    info = gpu.inspect_log(raw)
    if (info["gpu"] != chip or not info["gpu_verified"] or not info["metal_log"]
            or info["dflash"] is not cfg.tree or set(info["kernels"]) != kernels
            or (cfg.tree and (info["feature_transport"] != "device" or "tree8" not in kernels))
            or (not cfg.tree and kernels)):
        raise RuntimeError("Could not confirm all model layers and the selected kernels on Metal.")
    if cfg.adaptive:
        lines = set(raw.splitlines())
        markers = {b"VOLNA_DSPARK ready", b"VOLNA_SPARK compact", b"VOLNA_SPARK guard",
                   b"VOLNA_DRAFT_DEPTH 5", b"VOLNA_ADAPT active 1.26"}
        if cfg.tuning.get("VOLNA_CLOSE") == "1":
            markers.add(b"VOLNA_CLOSE active")
        if cfg.tuning.get("VOLNA_RECHECK") == "1":
            markers.add(b"VOLNA_RECHECK active width=16")
        if (not markers.issubset(lines) or info["draft_vocab"] is not None
                or not kernels <= {"tree8","tree15"}
                or (b"VOLNA_SPARK_MIX active 2" in lines) != (cfg.spark_mix == 2)):
            raise RuntimeError("Could not confirm the selected DSpark profile on Metal.")
    if cfg.native:
        if kernels != {"tree8"} or not 24576 <= (info["draft_vocab"] or 0) < 128000:
            raise RuntimeError("Could not confirm the DFlash2 vocabulary and tree width.")
        # Check the complete log even when the last request was very short.
        if b"VOLNA_STREAM active target" not in raw or b"VOLNA_STREAM active draft" not in raw:
            raise RuntimeError("GPU graph replay unavailable.")
        if (b"VOLNA_PARALLEL active" in raw) != (cfg.draft_policy=="flow"):
            raise RuntimeError("Unexpected parallel dispatch mode.")
    return info


def block(cache, chip, mode, tasks, suite, *, family="text", variant="original"):
    cfg = configure(cache,mode,family)
    rows = []
    kernels = set()
    sources = [machine.supply()]
    with TemporaryFile() as log, settings(cfg.tuning), app.worker(cfg,log=log) as generate:
        def ask(prompt, cap):
            row = generate(prompt, 80 if cfg.tree else 1, cap, mode="text", tree=cfg.tree,
                           draft_width=8, tree_cost_ratio=1.34)
            # Warm-ups also dispatch kernels and are included in the process log.
            kernels.update(f'tree{p["width"]}' for p in row["passes"] if p["source"] == "tree")
            return row
        # One model in memory. Let shader compilation finish before cooling.
        ask(WARM,32)
        if suite == "standard":
            time.sleep(15)
            for _ in range(5):
                if machine.sample(cache)["thermal"] in (0,None):
                    break
                print("  Cooling for 15 s…",flush=True)
                time.sleep(15)
        with machine.Counters(cache) as counters:
            ask(WARM,96)
            first = machine.sample(cache)
            if (first["thermal"] or 0)>=2:
                raise RuntimeError("High thermal pressure. Allow the Mac to cool and retry.")
            counters.start()
            for lang,index,prompt in tasks:
                row = ask(prompt,CAP)
                if len(rows)+1 == len(tasks):
                    stats = counters.finish()
                sample = machine.sample(cache)
                inspect(row,cfg,log)
                rows.append(dict(case=f"{lang}_{index}",lang=lang,tokens=len(row["tokens"]),
                                 signature=signature(row),ttft_ms=row["ttft_ms"],wall_ms=row["wall_ms"],
                                 decode_ms=row["total_ms"]-row["ttft_ms"],sensors=sample))
                if cfg.adaptive and cfg.tuning.get("VOLNA_RECHECK") == "1":
                    # Local details only. The public summary keeps its exact schema.
                    rows[-1]["close"] = {k: row["close"][k] for k in
                                         ("checks", "changes", "ms", "batches", "vectors")}
                if (sample["thermal"] or 0)>=2:
                    raise RuntimeError("High thermal pressure. Allow the Mac to cool and retry.")
        proof = metal_proof(log,cfg,chip,kernels)
    sources.append(machine.supply())
    return dict(mode=mode, rows=rows, start=first, supply=sources, counters=stats, metal=proof,
                family=family, variant=variant)


def rate(rows):
    return round(1000*sum(r["tokens"]-1 for r in rows)/sum(r["decode_ms"] for r in rows),2)


def complete(vals, fun=mean):
    return round(fun(vals),2) if all(v is not None for v in vals) else None


def summarize(hardware,suite,blocks, *, family="text", variant="original"):
    identity = profiles.identity(family, variant)
    pairs = list(schedule(suite,family))
    if len(blocks)!=len(pairs):
        raise ValueError("Missing benchmark block.")
    reference = {}
    for b,(mode,tasks) in zip(blocks,pairs):
        if (b.get("family", "text"), b.get("variant", "original")) != (family, variant):
            raise ValueError("Cannot combine different models or weight variants.")
        if b["mode"] != mode or [r["case"] for r in b["rows"]] != [f"{l}_{i}" for l,i,_ in tasks]:
            raise ValueError("Wrong prompt order.")
        if mode=="greedy":
            for r in b["rows"]:
                reference.setdefault(r["case"],r["signature"])
    runs, series, low = [], {}, []
    sources = {s for b in blocks for s in b["supply"]}
    for mode in schema.modes(family):
        group = [b for b in blocks if b["mode"]==mode]
        rows = [r for b in group for r in b["rows"]]
        matches = sum(r["signature"]==reference[r["case"]] for r in rows)
        samples = [[b["start"]]+[r["sensors"] for r in b["rows"]] for b in group]
        series[mode] = [[s["temp"] for s in batch] for batch in samples]
        temps = [v for batch in series[mode] for v in batch if v is not None]
        states = [s["thermal"] for batch in samples for s in batch]
        low.extend(s["low"] for batch in samples for s in batch)
        elapsed = sum(b["counters"]["seconds"] for b in group)
        energies = [b["counters"]["joules"] for b in group]
        energy = sum(energies) if None not in energies else None
        tokens = sum(r["tokens"] for r in rows)
        runs.append(dict(mode=mode,responses=len(rows),matches=matches,tokens=tokens,tps=rate(rows),
            ru_tps=rate([r for r in rows if r["lang"]=="ru"]),en_tps=rate([r for r in rows if r["lang"]=="en"]),
            ttft_ms=complete([r["ttft_ms"] for r in rows]),wall_ms=complete([r["wall_ms"] for r in rows]),
            temp_start_c=complete([batch[0] for batch in series[mode]]),
            temp_end_c=complete([batch[-1] for batch in series[mode]]),
            temp_peak_c=max(temps, default=None), thermal_max=complete(states,max),
            gpu_watts=round(energy/elapsed,2) if energy else None,
            joules_1k=round(energy*1000/tokens,2) if energy else None,
            gpu_top_pct=complete([b["counters"]["top_pct"] for b in group])))
    return dict(**identity,suite=suite,hardware=hardware,
                power=next(iter(sources)) if len(sources)==1 else "mixed",
                low_power=True if any(low) else None if None in low else False,runs=runs),series


def run(cache,suite, *, family="text", variant="original", weights=None):
    profiles.verify_links(cache, family, variant, weights)
    device = machine.hardware()
    print(f'{device["device"]} · {device["chip"]} · {device["ram_gb"]} GiB · {suite} · '
          f'{schema.MODELS[family]} · {variant} · RU/EN text',flush=True)
    pairs = list(schedule(suite,family))
    blocks = []
    for idx,(mode,tasks) in enumerate(pairs,1):
        print(f"[{idx}/{len(pairs)}] {schema.MODE_LABELS[mode]} · {len(tasks)} prompts · warm-up"+
              (" and cooldown" if suite=="standard" else ""),flush=True)
        b = block(cache,device["chip"],mode,tasks,suite,family=family,variant=variant)
        blocks.append(b)
        print(f'  {rate(b["rows"]):.2f} tok/s · last GPU sample {b["rows"][-1]["sensors"]["temp"] or "n/a"} °C',flush=True)
    public,series = summarize(device,suite,blocks,family=family,variant=variant)
    return public,series,blocks
