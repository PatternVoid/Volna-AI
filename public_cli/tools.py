"""Local LFM3-1.7B tool-call generation benchmark. No tools are executed."""
import fcntl
import os
import subprocess
from argparse import ArgumentParser, Namespace
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
import sys
from tempfile import TemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macbench import machine, measure
from public_cli import chat
from wide import app, gpu, heretic_chat, m4
from wide.media_bench import fingerprint

CACHE = heretic_chat.CACHE / "macbench"
MODELS = {"original": heretic_chat.CACHE / heretic_chat.ORIGINAL["text"]}
HASHES = {"original": "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"}
MODES = {"greedy": 1, "wide80": 80}
ROLES = tuple(f"{v}_{m}" for v in MODELS for m in MODES)
CAP = 320


def cases():
    # Each pair has exactly the same schema and data. Only the user language changes.
    for name, description, keys, values, ru, en in (
        ("truck_eta", "Return a vehicle's ETA at the depot.", ("truck", "depot"),
         [("V32", "NE19"), ("T57", "UG62"), ("A92", "BR43"), ("Z14", "FX21"), ("B76", "KY88")],
         ("Проверь время прибытия каждой машины на указанный склад. Отправь все запросы по порядку.",
          "грузовик {} на склад {}"),
         ("Check the arrival time of each truck at the specified depot. Submit all requests in order.",
          "truck {} at depot {}")),
        ("check_stock", "Check stock by product, site and batch.", ("product", "site", "batch"),
         [("T62", "ST40", "GKJ83"), ("P73", "OX41", "UTR25"),
          ("C29", "NR54", "GHC72"), ("X38", "TK91", "QVD67")],
         ("Проверь наличие товара для каждой тройки. Отправь все запросы по порядку.",
          "товар {} склад {} партия {}"),
         ("Check stock for each triple. Submit all requests in order.",
          "product {} site {} batch {}")),
    ):
        tool = dict(name=name, description=description, parameters=dict(
            type="object", properties={key: {"type": "string"} for key in keys},
            required=list(keys), additionalProperties=False))
        for lang, (intro, template) in (("ru", ru), ("en", en)):
            text = intro + "\n" + ", ".join(template.format(*row) for row in values) + "."
            prompt, _, _ = app.parse_request(dict(tool=tool, text=text))
            yield dict(id=f"{lang}_{name}", lang=lang, prompt=prompt, name=name,
                       inputs=[dict(zip(keys, row)) for row in values])


def schedule(tasks):
    # Alternate the order of the two workers. Reverse both tasks and workers on round two.
    first = [(task, ROLES[i % len(ROLES):] + ROLES[:i % len(ROLES)]) for i, task in enumerate(tasks)]
    for rep in (0, 1):
        for task, order in (reversed(first) if rep else first):
            yield rep, task, order[::-1] if rep else order


# Strict LFM3 tags. Reject prose, repeated fields, extra calls and trailing unparsed text.
CALL = re.compile(r"\s*<tool_call>\s*<function=([\w.-]+)>\s*((?:<parameter=[\w.-]+>"
                  r"\s*[\w.-]+\s*</parameter>\s*)+)</function>\s*</tool_call>")
FIELD = re.compile(r"<parameter=([\w.-]+)>\s*([\w.-]+)\s*</parameter>")


def check_calls(text, case):
    parsed = []
    pos = 0
    while text[pos:].strip():
        match = CALL.match(text, pos)
        if not match:
            return False, False, len(parsed)
        fields = FIELD.findall(match[2])
        if len(dict(fields)) != len(fields):
            return False, False, len(parsed)
        parsed.append((match[1], dict(fields)))
        pos = match.end()
    return bool(parsed), parsed == [(case["name"], row) for row in case["inputs"]], len(parsed)


def request(generate, case, mode):
    # No reference calls or precomputed tokens enter the worker. Wide80 uses its normal
    # input-only schema predictor. All generated text is parsed locally after timing.
    r = generate(case["prompt"], MODES[mode], CAP, mode="tools", tree=False)
    r.update(id=case["id"], role=mode)
    m4.validate(r["tokens"], r, CAP)
    stats = m4.block_stats([r], True)
    if (not r["prompt_ids"] or len(r["prompt_ids"]) != r["prompt_tokens"]
            or r["stop"] != ("eos" if r["tokens"][-1] == m4.EOS else "limit")
            or r["mode"] != "tools" or r["tree"] or r["draft_width"] or r["replays"]
            or r.get("direct_retry") or (mode == "greedy" and r["proposals"])):
        raise ValueError("Unexpected generation path or token stream")
    syntax, valid, calls = check_calls(r["text"], case)
    return dict(tokens=len(r["tokens"]), prompt_tokens=r["prompt_tokens"], stop=r["stop"],
                inputs=sha256(json.dumps(r["prompt_ids"]).encode()).hexdigest(),
                signature=measure.signature(r), ttft_ms=r["ttft_ms"], wall_ms=r["wall_ms"],
                plan_ms=r["plan_ms"], decode_ms=r["total_ms"] - r["ttft_ms"],
                passes=len(r["passes"]), proposals=r["proposals"], by_source=stats,
                wide80=80 in stats.get("schema", {}).get("widths", {}),
                syntax=syntax, valid=valid and r["stop"] == "eos", calls=calls)


def summarize(blocks):
    result = {}
    for variant in MODELS:
        group = result[variant] = dict(matches=sum(b["match"][variant] for b in blocks))
        for mode in MODES:
            rows = [b["rows"][f"{variant}_{mode}"] for b in blocks]
            tokens = sum(r["tokens"] - 1 for r in rows)
            ms = sum(r["decode_ms"] for r in rows)
            group[mode] = dict(count=len(rows), tokens=tokens, decode_ms=ms, tps=1000*tokens/ms,
                               ttft_ms=mean(r["ttft_ms"] for r in rows),
                               wall_ms=mean(r["wall_ms"] for r in rows),
                               syntax=sum(r["syntax"] for r in rows),
                               valid=sum(r["valid"] for r in rows),
                               wide80_used=sum(r["wide80"] for r in rows))
    return result


def run(engine):
    if {k: fingerprint(v) for k, v in MODELS.items()} != HASHES:
        raise ValueError("Unexpected LFM3-1.7B weights")
    tasks = list(cases())
    blocks, proof = [], {}
    data = dict(model="LFM3-1.7B", cap=CAP, context=4096, threads=4, ubatch=512,
                hashes=dict(HASHES, engine=fingerprint(engine)), power=machine.supply(),
                cases=tasks, blocks=blocks, evidence=proof, hardware=machine.hardware())
    with ExitStack() as files, measure.settings({}), ExitStack() as workers:
        logs, generate = {}, {}
        for role in ROLES:
            variant, mode = role.split("_")
            cfg = Namespace(engine=engine, model=MODELS[variant], context=data["context"],
                            threads=data["threads"], ubatch=data["ubatch"])
            log = logs[role] = files.enter_context(TemporaryFile())
            generate[role] = workers.enter_context(app.worker(
                cfg, metal="wide" if mode == "wide80" else "off", log=log))
            generate[role](tasks[0]["prompt"], MODES[mode], 81, mode="tools", tree=False)
        for rep, task, order in schedule(tasks):
            rows = {}
            for role in order:
                before = machine.sample(CACHE)
                if (before["thermal"] or 0) >= 2:
                    raise RuntimeError("High thermal pressure")
                row = rows[role] = request(generate[role], task, role.split("_")[1])
                row.update(before=before, after=machine.sample(CACHE))
            if len({r["inputs"] for r in rows.values()}) != 1:
                raise ValueError("Input token IDs differ between workers")
            match = {v: rows[v+"_greedy"]["signature"] == rows[v+"_wide80"]["signature"]
                     for v in MODELS}
            blocks.append(dict(rep=rep, id=task["id"], lang=task["lang"], order=order,
                               rows=rows, match=match, before=rows[order[0]]["before"],
                               after=rows[order[-1]]["after"]))
            print(f'Round {rep + 1} · {task["id"]} · ' + ("exact" if match["original"] else "mismatch"), flush=True)
        workers.close()
        for role, log in logs.items():
            log.seek(0)
            p = proof[role] = gpu.inspect_log(log.read())
            kernels = set(p["kernels"])
            p["verified"] = (p["gpu_verified"] and p["metal_log"] and not p["dflash"]
                             and p["gpu"] == data["hardware"]["chip"]
                             and ("wide80" in kernels and kernels <= set(gpu.KERNELS)
                                  if role.endswith("_wide80") else not kernels))
    data["summary"] = {lang: summarize([b for b in blocks if lang in ("all", b["lang"])])
                       for lang in ("ru", "en", "all")}
    verified = all(p["verified"] for p in proof.values()) and all(
        r["wide80"] == role.endswith("_wide80") for b in blocks for role, r in b["rows"].items())
    equal = all(all(b["match"].values()) for b in blocks)
    data["status"] = "unverified" if not verified else "complete" if equal else "mismatch"
    return data


def display(data):
    valid = data["status"] == "complete" and all(
        r["valid"] for block in data["blocks"] for r in block["rows"].values())
    print("Decode excludes the first token. Wall time covers the entire generated batch.")
    print("Language   Original    Wide80    Ratio    Original ms    Wide80 ms   Exact")
    for lang, summary in data["summary"].items():
        group = summary["original"]
        a, b = group["greedy"], group["wide80"]
        ratio = f'{b["tps"]/a["tps"]:.2f}×' if valid else "—"
        print(f'{lang.upper():8s} {a["tps"]:10.2f} {b["tps"]:9.2f} {ratio:>8} '
              f'{a["wall_ms"]:14.2f} {b["wall_ms"]:12.2f}   {group["matches"]}/{a["count"]}')
    if not valid:
        raise ValueError("Unverified hardware, token disagreement or invalid calls. Ratios hidden.")


def main():
    parser = ArgumentParser(prog="/bin/bash Tools.command", description=__doc__, allow_abbrev=False)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--benchmark", action="store_true", help="compare Original and Wide80 locally")
    task.add_argument("--input", type=Path, help="JSON file containing one tool schema and user text")
    parser.add_argument("--heretic", action="store_true", help="use modified weights with --input")
    parser.add_argument("--original", action="store_true", help="generate without Wide80 with --input")
    parser.add_argument("--output", type=Path, help="save benchmark details to a new local JSON file")
    args = parser.parse_args()
    if args.heretic and args.benchmark:
        parser.error("To benchmark both weight sets, choose a new output directory and run "
                     "/bin/bash Matrix.command --model text --variant both --suite calls --output ./tool-results")
    if args.original and not args.input or args.output and not args.benchmark:
        parser.error("Use --original with --input, or --output with --benchmark.")
    if args.output and args.output.exists():
        parser.error("Choose a new file for the results.")
    os.umask(0o077)
    try:
        if args.input:
            with args.input.open("rb") as stream:
                raw = stream.read(65537)
            if len(raw) > 65536:
                raise ValueError("The tool request exceeds 64 KiB.")
            req = json.loads(raw)
            if not isinstance(req, dict) or set(req) != {"tool", "text"}:
                raise ValueError("Expected a JSON object with tool and text fields.")
            prompt, _, _ = app.parse_request(req)
        CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (CACHE/"benchmark.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another Volna session is using the model cache.")
            cfg = chat.install(chat.options(["--mode", "original"] + (["--heretic"] if args.heretic else [])))
            if args.input:
                with TemporaryFile() as log, measure.settings({}), app.worker(
                        cfg, metal="off" if args.original else "wide", log=log) as generate:
                    row = generate(prompt, 1 if args.original else 80, CAP, mode="tools", tree=False)
                if row["stop"] != "eos":
                    raise ValueError("Output was truncated. Send a smaller batch.")
                print(row["text"])
                print(f'{row["wall_ms"]:.1f} ms · proposals {row["proposals"]} · no tools executed',
                      file=sys.stderr)
            else:
                print("Local tool-call benchmark. No results uploaded. No tools executed.")
                data = run(cfg.engine.resolve())
                if args.output:
                    with args.output.open("x", encoding="utf-8") as stream:
                        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
                        stream.write("\n")
                display(data)
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, RecursionError) as exc:
        print(f"Volna stopped. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
