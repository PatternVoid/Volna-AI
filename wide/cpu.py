"""Choose threads and a decode strategy for Linux x86-64 on independent prompts."""
from argparse import ArgumentParser, SUPPRESS
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import NamedTemporaryFile, TemporaryFile

if __package__:
    from . import app, gpu, m4, portable, qualify
else:
    import app, gpu, m4, portable, qualify

# No questions or target responses from the measurement archive.
PROMPTS = {
    "text": [qualify.FREE["text"], app.parse_request(dict(
        text="Explain in three paragraphs why the moon looks different throughout the month."))[0],
        app.parse_request(dict(text="Напиши начало детективного рассказа о пропавшем зеркале в старом отеле."))[0],
        app.parse_request(dict(text="Write the opening of a story about a violinist who misses the last train."))[0]],
    "code": [qualify.FREE["code"], app.parse_request(dict(
        text="Напиши на Python функцию для подсчёта частот слов в строке и покажи два примера.", mode="code"))[0]]
}
MODES = {"greedy": 1, "linear4": 4, "linear": 8, "tree8": 8, "tree15": 15, "adaptive": 0}


def available():
    count = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return count


def thread_grid(limit):
    if limit < 1:
        raise ValueError("Нужно хотя бы одно ядро.")
    return sorted({min(n, limit) for n in [2, 4, 6, 8, 12, 16, limit]})


def config(args, role, threads):
    cfg = copy(args)
    cfg.threads = threads
    cfg.tree = role in ("tree8", "tree15", "adaptive")
    if role == "greedy":
        cfg.draft = None
    return cfg


def invoke(generate, role, mode, prompt, cap):
    return generate(prompt, 1 if role == "greedy" else 80, cap, mode=mode,
                    tree=role in ("tree8", "tree15", "adaptive"), draft_width=8 if role == "greedy" else MODES[role])


def display_answer(text, mode="text", question=""):
    """Hide an orphan marker only at an edge or between identical answers."""
    marker = "</think>"
    if mode != "text" or marker in question or "<think>" in text or text.count(marker) != 1:
        return text
    before, after = text.split(marker)
    if not before.strip() or before.strip() == after.strip():
        return after.lstrip("\r\n")
    if not after.strip():
        return before.rstrip("\r\n")
    return text


def probe(args, role, threads, prompts, cap):
    rows = []
    cfg = config(args, role, threads)
    with TemporaryFile() as log:
        with app.worker(cfg, log=log) as generate:
            invoke(generate, role, "text", PROMPTS["text"][0], 20)
            for identity, mode, prompt in prompts:
                r = invoke(generate, role, mode, prompt, cap)
                m4.validate(r["tokens"], r, cap)
                r.update(role=role, id=identity, cap=cap)
                stats = m4.block_stats([r], True)
                if r["replays"] or r["tree"] != cfg.tree or r["mode"] != mode:
                    raise ValueError("Неверный режим или повтор префикса")
                if cfg.tree and (not m4.tree_passes_match(r, MODES[role])
                                 or stats.get("tree", {}).get("invalid_passes", 1)):
                    raise ValueError("Не подтверждена проверка дерева")
                if role.startswith("linear") and ("dflash" not in stats or
                        max(stats["dflash"]["widths"]) > MODES[role]):
                    raise ValueError("Не подтверждена ширина DFlash2")
                fingerprint = sha256(json.dumps([r["prompt_ids"], r["tokens"], r["stop"]]).encode()).hexdigest()
                rows.append(dict(id=identity, mode=mode, fingerprint=fingerprint, count=len(r["tokens"]),
                                 ms=r["total_ms"], tps=r["decode_tps"]))
        log.seek(0)
        raw = log.read()
        evidence = gpu.inspect_log(raw)
        if evidence["gpu"] or evidence["gpu_layers"] or evidence["dflash"] != (role != "greedy"):
            raise ValueError("Не подтверждён режим CPU")
        if cfg.draft and os.getenv("VOLNA_CPU_VNNI") == "1" and b"VOLNA_CPU_VNNI active mode=1 " not in raw:
            raise ValueError("Не подтверждено ядро VNNI")
        if cfg.draft and os.getenv("VOLNA_DRAFT_IDS") and not evidence["draft_vocab"]:
            raise ValueError("Не подтверждён словарь DFlash2")
    return dict(role=role, threads=threads, rows=rows, vocab=evidence["draft_vocab"],
                head4=b"VOLNA_CPU_HEAD4 active mode=1 " in raw)


def select(runs, mode):
    def series(run):
        return {row["id"]: row for row in run["rows"] if row["mode"] == mode}
    baseline = series(runs[0])
    if runs[0]["role"] != "greedy" or not baseline:
        raise ValueError("Нет контрольных ответов")
    best = runs[0]["role"]
    target = sum(r["ms"] for r in baseline.values()) * 0.97
    for run in runs[1:]:
        rows = series(run)
        if rows.keys() != baseline.keys() or any(rows[k]["fingerprint"] != ref["fingerprint"]
                                                for k, ref in baseline.items()):
            continue
        # Factual explanations can be much more predictable than fiction.
        # Do not let one easy prompt mask a large slowdown on another one.
        if any(rows[k]["ms"] > 1.10 * ref["ms"] for k, ref in baseline.items()):
            continue
        cost = sum(r["ms"] for r in rows.values())
        if cost < target:
            best, target = run["role"], cost
    return best


def fingerprint(args):
    cpu = portable.cpu_info(args.threads)
    digest = sha256(args.engine.read_bytes())
    digest.update(Path(__file__).read_bytes())
    for name in ("VOLNA_CPU_HEAD4", "VOLNA_CPU_VNNI", "OMP_PROC_BIND", "OMP_PLACES", "OMP_NUM_THREADS", "OMP_DYNAMIC"):
        digest.update(repr((name, os.environ.get(name))).encode())
    if os.environ.get("VOLNA_DRAFT_IDS"):
        digest.update(Path(os.environ["VOLNA_DRAFT_IDS"]).read_bytes())
    digest.update(json.dumps([cpu, PROMPTS], sort_keys=True).encode())
    return digest.hexdigest()


def tune(args):
    # Scan in both directions to reduce order effects. A different sequence
    # cannot win by ending early. Recheck all strategies at the chosen count.
    brief = [("threads", "text", PROMPTS["text"][1])]
    trials = []
    grid = thread_grid(args.threads)
    for n in grid + grid[::-1]:
        r = probe(args, "greedy", n, brief, 40)
        trials.append(r)
        print(f'{n} потоков · {r["rows"][0]["tps"]:.1f} ток/с', file=sys.stderr, flush=True)
    ref = trials[0]["rows"][0]["fingerprint"]
    valid = [n for n in grid if all(t["rows"][0]["fingerprint"] == ref for t in trials if t["threads"] == n)]
    if not valid:
        raise ValueError("На повторе изменились токены контрольного ответа.")
    costs = {n: median(t["rows"][0]["ms"] for t in trials if t["threads"] == n) for n in valid}
    threads = min(n for n in valid if costs[n] <= 1.03*min(costs.values()))
    cases = [(mode+str(i), mode, prompt) for mode in PROMPTS for i, prompt in enumerate(PROMPTS[mode])]
    runs = []
    for role in MODES:
        runs.append(probe(args, role, threads, cases, 80))
        print(portable.display_mode(role), [round(row["ms"]) for row in runs[-1]["rows"]], "мс", file=sys.stderr, flush=True)
    choices = {mode: select(runs, mode) for mode in PROMPTS}
    report = dict(key=fingerprint(args), cpu=portable.cpu_info(args.threads), threads=threads,
                  selected=choices, trials=trials, runs=runs)
    with NamedTemporaryFile(mode="w", dir=args.profile.parent, delete=False) as out:
        json.dump(report, out, allow_nan=False)
    os.replace(out.name, args.profile)
    return report


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("engine", "model", "draft", "profile"):
        p.add_argument(key, type=Path)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--mode", choices=tuple(PROMPTS), default="text")
    p.add_argument("--ask")
    p.add_argument("--original", dest="greedy", action="store_true")
    p.add_argument("--greedy", action="store_true", help=SUPPRESS)
    p.add_argument("--tune", action="store_true")
    p.set_defaults(context=4096, ubatch=512)
    args = p.parse_args()
    if args.threads < 1 or not (args.tune or args.ask) or (args.greedy and not args.ask):
        p.error("Нужны положительное число потоков и --tune или --ask")
    args.threads = min(args.threads, available())
    if args.tune:
        policy = tune(args)
    else:
        policy = json.loads(args.profile.read_text()) if args.profile.is_file() else {}
        if policy.get("key") != fingerprint(args):
            print("Нет актуальной калибровки. Используется Original.", file=sys.stderr)
            policy = dict(threads=args.threads, selected={m:"greedy" for m in PROMPTS})
    n, selected = policy["threads"], policy["selected"]
    if type(n) is not int or not 1 <= n <= args.threads or any(selected[m] not in MODES for m in PROMPTS):
        raise ValueError("Недопустимый профиль CPU")
    print(f"CPU · {n} потоков · текст {portable.display_mode(selected['text'])} · код {portable.display_mode(selected['code'])}", file=sys.stderr)
    if args.ask:
        prompt = app.parse_request(dict(text=args.ask, mode=args.mode))[0]
        role = "greedy" if args.greedy else selected[args.mode]
        if args.greedy:
            print("Для этого ответа выбран Original.", file=sys.stderr)
        with TemporaryFile() as log, app.worker(config(args, role, n), log=log) as generate:
            row = invoke(generate, role, args.mode, prompt, 512)
        print(display_answer(row["text"], args.mode, args.ask))
        print(f'{row["decode_tps"]:.1f} ток/с · {row["total_ms"]:.1f} мс', file=sys.stderr)


if __name__ == "__main__":
    main()
