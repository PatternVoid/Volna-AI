"""Choose verification width and Metal projections on the current Mac."""
import argparse
from contextlib import contextmanager
from copy import copy
import json
import math
import os
from pathlib import Path
import platform
import signal
from statistics import median
import sys
import tempfile

if __package__:
    from . import app, m4
    from .gpu import KERNELS, inspect_log
else:
    import app, m4
    from gpu import KERNELS, inspect_log


def task(name, description, fields, text):
    params = dict(type="object", properties={k: {"type": "string"} for k in fields},
                  required=fields, additionalProperties=False)
    tool = dict(name=name, description=description, parameters=params)
    return app.parse_request(dict(text=text, tool=tool))[0]


TASKS = {
    "trucks": task("truck_eta", "Get the arrival time of a truck at its destination depot.", ["truck", "depot"],
                   "Уточни время прибытия каждой машины. грузовик B42 на склад KA18, грузовик N73 на склад PV29, "
                   "грузовик H56 на склад DL36, грузовик J21 на склад MW47 и грузовик R95 на склад BX53. "
                   "Выполни все пять запросов сразу."),
    "sensors": task("read_sensor", "Получить текущее показание датчика в теплице.", ["greenhouse", "sensor"],
                    "Запроси показания всех датчиков по очереди. Теплица H41 датчик R15, "
                    "теплица H32 датчик T72, теплица H26 датчик R37, теплица H17 датчик T84. "
                    "Вызови функцию отдельно для каждой пары, без пояснений."),
}
# Independent of all calibration references and of the archived M4 workload.
FREE = {
    "text": app.parse_request(dict(mode="text", text="Как образуется роса? Объясни простыми словами, почему утром трава мокрая, даже если не было дождя."))[0],
    "code": app.parse_request(dict(mode="code", text="Write a JavaScript function that returns the first non-repeating character of a string. Include two tests."))[0],
}
WIDTHS = (4, 8, 16)
TREE_POLICIES = {"8": (8,), "15": (8, 15), "adaptive": (8, 15, 0), "auto": (8, 15, 0)}
TREE_ROWS = {8: "free", 15: "tree15", 0: "adaptive"}
TREE_LABELS = {8: "tree", 15: "tree15", 0: "adaptive"}
TIMEOUT = 180
MIN_RATIO = 1.03


def timeout(*_):
    raise TimeoutError("Истекло время запуска или замера Wide")


@contextmanager
def session(args, mode, evidence):
    with tempfile.TemporaryFile() as log:
        previous = signal.signal(signal.SIGALRM, timeout)
        signal.setitimer(signal.ITIMER_REAL, TIMEOUT)
        try:
            with app.worker(args, metal=mode, log=log) as generate:
                try:
                    yield generate
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        log.seek(0)
        evidence.update(inspect_log(log.read()))


def block(args, mode, rep):
    rows, free, evidence = {}, {}, {}
    linear = copy(args)
    linear.tree = False
    with session(linear, mode, evidence) as generate:
        generate(TASKS["trucks"], 80, 81)
        short = generate(TASKS["trucks"], 16, 18)
        short.pop("text", None)
        order = list(TASKS) if rep == 0 else list(reversed(TASKS))
        for key in order:
            row = generate(TASKS[key], 80, 320)
            row.pop("text", None)
            rows[key] = row
        if args.draft:
            # Include a greedy check and warm the eight-position path.
            generate(FREE["text"], 8, 9, mode="text", draft_width=8)
            for kind in (list(FREE) if rep == 0 else list(reversed(FREE))):
                free[kind] = {}
                for width in ((1, *WIDTHS) if rep == 0 else (*reversed(WIDTHS), 1)):
                    row = generate(FREE[kind], 1 if width == 1 else 80, 40,
                                   mode=kind, draft_width=8 if width == 1 else width)
                    row.pop("text", None)
                    free[kind][str(width)] = row
    return dict(mode=mode, round=rep + 1, short=short, rows=rows, free=free, **evidence)


def tree_cost_ratio(run):
    # Ignore lookup, linear tails and the eight-node tail of a fixed 15.
    costs = {}
    for width in (8, 15):
        values = [step["elapsed_ms"] + step["draft_ms"]
                  for row in run[TREE_ROWS[width]].values() for step in row["passes"]
                  if step["source"] == "tree" and step["width"] == width]
        if not values or any(not math.isfinite(ms) or ms <= 0 for ms in values):
            return None
        costs[width] = median(values)
    return max(1.02, min(1.5, costs[15] / costs[8]))


def tree_block(args, mode, rep, ratios):
    run = dict(mode=mode, round=rep + 1)
    widths = list(TREE_POLICIES[args.width_policy])
    kinds = list(FREE) if rep == 0 else list(reversed(FREE))
    if rep:
        widths.reverse()
    with session(args, mode, run) as generate:
        for width in widths:
            if width:
                generate(FREE["text"], 80, 17, mode="text", draft_width=width, tree=True)
        for width in widths:
            options = {}
            if width == 0:
                # Freeze a single cost estimate per projection mode before
                # timing adaptive requests. Reuse it in round two and at inference.
                if not rep:
                    ratios[mode] = tree_cost_ratio(run)
                run["tree_cost_ratio"] = ratios[mode]
                if ratios[mode] is None:
                    continue
                options["tree_cost_ratio"] = ratios[mode]
            rows = run[TREE_ROWS[width]] = {}
            for kind in kinds:
                row = generate(FREE[kind], 80, 40, mode=kind, draft_width=width, tree=True, **options)
                row.pop("text", None)
                rows[kind] = row
    return run


def check(row, short=False, free=False):
    for ids in (row["prompt_ids"], row["tokens"]):
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("Некорректные токены Wide")
    passes = row["passes"]
    if (not all(1 <= p["emitted"] <= p["width"] <= 80 and p["emitted"] == p["accepted"] + 1 for p in passes)
            or sum(p["emitted"] for p in passes) + 1 != len(row["tokens"])):
        raise ValueError("Некорректный журнал проходов")
    if short:
        return (row["replays"] == 0 and row["stop"] == "limit" and 124900 not in row["tokens"] and
                [(p["width"], p["emitted"]) for p in passes] == [(16, 16), (1, 1)])
    first, total, wall = row["ttft_ms"], row["total_ms"], row["wall_ms"]
    if not all(math.isfinite(t) for t in (first, total, wall)) or not 0 < first < total <= wall:
        raise ValueError("Некорректные таймеры Wide")
    if free:
        return (row["replays"] == 0 and 1 < len(row["tokens"]) <= 40
                and 124900 not in row["tokens"][:-1]
                and ((row["stop"] == "limit" and len(row["tokens"]) == 40 and row["tokens"][-1] != 124900)
                     or (row["stop"] == "eos" and row["tokens"][-1] == 124900)))
    return (row["replays"] == 0 and row["stop"] == "eos" and
            row["tokens"][-1] == 124900 and 124900 not in row["tokens"][:-1] and
            any(p["width"] == p["emitted"] == 80 for p in passes))


def evaluate_tools(report):
    reference = {}
    for run in report["runs"]:
        for key, row in {"short": run["short"], **run["rows"]}.items():
            if not check(row, short=key == "short"):
                return f"{key} · неожиданные размеры проходов, повтор префикса или неполный ответ"
            trajectory = [(p["width"], p["accepted"], p["emitted"]) for p in row["passes"]]
            trace = (row["prompt_ids"], row["tokens"], trajectory)
            if reference.setdefault(key, trace) != trace:
                return f"{key} · расхождение токенов или проходов"
    summary = {}
    for mode in ("off", "wide"):
        rows = [row for run in report["runs"] if run["mode"] == mode for row in run["rows"].values()]
        decode = sum(row["total_ms"] - row["ttft_ms"] for row in rows)
        count = sum(len(row["tokens"]) - 1 for row in rows)
        summary[mode] = dict(decode_ms=decode, decode_tokens=count, decode_tps=1000 * count / decode,
                             wall_ms=sum(row["wall_ms"] for row in rows))
    summary["decode_ratio"] = summary["wide"]["decode_tps"] / summary["off"]["decode_tps"]
    summary["wall_ratio"] = summary["wide"]["wall_ms"] / summary["off"]["wall_ms"]
    report["summary"] = summary
    print(f"Скорость {summary['decode_ratio']:.3f}× · суммарное время {summary['wall_ratio']:.3f}×")
    if summary["decode_ratio"] < MIN_RATIO or summary["wall_ratio"] > 1:
        return "Ускорение не подтверждено"
    return ""


def choose_free(runs, kind):
    # Real, same-checkpoint greedy responses are the only calibration oracle.
    # A difference disqualifies this width, independently of the other modes.
    reference = runs[0]["free"][kind]["1"]
    metrics = {}
    eligible, traces = [], {}
    for mode in ("off", "wide"):
        for width in (1, *WIDTHS):
            rows = [r["free"][kind][str(width)] for r in runs if r["mode"] == mode]
            valid = True
            for row in rows:
                trajectory = [(p["source"], p["width"], p["emitted"]) for p in row["passes"]]
                valid &= (check(row, free=True) and row["tokens"] == reference["tokens"]
                          and row["prompt_ids"] == reference["prompt_ids"] and row["stop"] == reference["stop"]
                          and traces.setdefault(width, trajectory) == trajectory)
                if width == 1:
                    valid &= all(p["width"] == 1 for p in row["passes"])
                else:
                    valid &= any(p["source"] == "dflash" and p["width"] == width for p in row["passes"])
            ms = sum(r["total_ms"] - r["ttft_ms"] for r in rows)
            stat = dict(valid=valid, wall_ms=sum(r["wall_ms"] for r in rows),
                        decode_tps=1000 * sum(len(r["tokens"]) - 1 for r in rows) / ms)
            metrics[f"{mode}_{width}"] = stat
            if not valid or width == 1:
                continue
            if mode == "wide":
                stock = metrics[f"off_{width}"]
                if (not stock["valid"] or stat["decode_tps"] < MIN_RATIO * stock["decode_tps"]
                        or stat["wall_ms"] > stock["wall_ms"]):
                    continue
            eligible.append((stat["wall_ms"], mode, width))
    if not metrics["off_1"]["valid"] or not metrics["wide_1"]["valid"] or not eligible:
        return dict(width=8, custom=False, verified=False), metrics
    wall, mode, width = min(eligible)
    return dict(width=width, custom=mode == "wide", verified=True,
                faster_than_greedy=wall < metrics["off_1"]["wall_ms"]), metrics


def tree_metric(selected, kind, width, baseline):
    rows, passes = [], []
    valid = len(selected) == 2
    ref = baseline["free"][kind]["1"]
    for run in selected:
        row = run.get(TREE_ROWS[width], {}).get(kind)
        if row is None:
            return dict(valid=False, passes=0)
        rows.append(row)
        trees = [p for p in row["passes"] if p["source"] == "tree"]
        actual = {p["width"] for p in trees}
        markers = set(run["kernels"])
        valid &= (run["gpu_verified"] and run["gpu"] == baseline["gpu"] and run["dflash"]
                  and check(row, free=True) and m4.tree_passes_match(dict(row, cap=40), width)
                  and (not width or width in actual)
                  and all(row[k] == ref[k] for k in ("prompt_ids", "tokens", "stop"))
                  and all(f"tree{n}" in markers for n in actual))
        if run["mode"] == "wide":
            valid &= all(("eight" if n == 8 else "tile") in markers for n in actual)
        else:
            valid &= markers <= set(m4.TREE_KERNELS)
        if width == 0:
            valid &= row.get("tree_cost_ratio") == run["tree_cost_ratio"] == selected[0]["tree_cost_ratio"]
        passes.extend(trees)
    stats = m4.tree_stats(passes) if passes else {}
    valid &= not stats.get("invalid_passes", 1) and bool(stats.get("branching_passes"))
    ms = sum(r["total_ms"] - r["ttft_ms"] for r in rows)
    widths = {n: sum(p["width"] == n for p in passes) for n in m4.TREE_WIDTHS}
    return dict(valid=valid, wall_ms=sum(r["wall_ms"] for r in rows), widths=widths,
                decode_tps=1000 * sum(len(r["tokens"]) - 1 for r in rows) / ms,
                passes=len(passes), **stats)


def choose_tree(report, kind, choice, metrics):
    runs = report.get("tree_runs", [])
    if len(runs) != 4 or not metrics["off_1"]["valid"]:
        return choice
    compare = [metrics["off_1"]]
    if choice["verified"]:
        compare.append(metrics[("wide_" if choice["custom"] else "off_") + str(choice["width"])])
    policy = report.get("width_policy", "8")
    widths = TREE_POLICIES[policy]
    candidates = []
    for width in widths:
        label = TREE_LABELS[width]
        for mode in ("off", "wide"):
            selected = [run for run in runs if run["mode"] == mode]
            stat = tree_metric(selected, kind, width, report["runs"][0])
            metrics[f"{mode}_{label}"] = stat
            if not stat["valid"] or (report["force_tree"] and policy != "auto" and width != widths[-1]):
                continue
            wall, tps = stat["wall_ms"], stat["decode_tps"]
            stock = metrics[f"off_{label}"]
            if mode == "wide" and stock["valid"] and (wall > stock["wall_ms"] or tps < MIN_RATIO * stock["decode_tps"]):
                continue
            faster = all(wall <= r["wall_ms"] and tps >= MIN_RATIO * r["decode_tps"] for r in compare)
            if faster or report["force_tree"]:
                candidate = dict(tree=True, width=width, verified=True, custom=mode == "wide", auto_selected=faster,
                                 faster_than_greedy=wall < metrics["off_1"]["wall_ms"])
                if width == 0:
                    candidate["tree_cost_ratio"] = selected[0]["tree_cost_ratio"]
                candidates.append(((not faster, wall, -tps), candidate))
    return min(candidates, key=lambda pair: pair[0])[1] if candidates else choice


def evaluate(report):
    runs = report["runs"]
    paired = bool(runs[0]["free"])
    for run in runs:
        if not run["gpu_verified"] or run["gpu"] != runs[0]["gpu"] or run["dflash"] != paired:
            return "Не удалось подтвердить загрузку всех слоёв на одном GPU"
        expected = list(KERNELS) if paired else [k for k in KERNELS if k != "eight"]
        if run["kernels"] != (expected if run["mode"] == "wide" else []):
            return "Маркеры ядер Metal не соответствуют режиму"
    reason = evaluate_tools(report)
    report["tools_reason"] = reason
    policy = report["policy"] = {"tools": dict(custom=not reason)}
    if paired:
        report["free"] = {}
        for kind, title in (("text", "Текст"), ("code", "Код")):
            choice, metrics = choose_free(runs, kind)
            choice = choose_tree(report, kind, choice, metrics)
            policy[kind] = choice
            report["free"][kind] = metrics
            label = "дерево" if choice.get("tree") else "линия"
            width_label = choice["width"] or "адаптивная"
            print(f"{title} · {label} · ширина {width_label} · " +
                  ("проекции Волны" if choice["custom"] else "штатные проекции Metal"))
            if not choice["verified"]:
                print("  Калибровка не подтвердила совпадение. Тестовый режим с шириной 8.")
            if choice.get("tree") and not choice["auto_selected"]:
                print("  Дерево выбрано вручную. Ускорение на калибровке не подтверждено.")
    if report.get("force_tree") and not all(policy.get(k, {}).get("tree") for k in FREE):
        return "Дерево не прошло проверку точности или активации Metal для текста и кода"
    return "" if any(c["custom"] or c.get("tree") for c in policy.values()) else reason


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv=None):
    parser = Parser(description="Проверить ускорение Metal на блоках по 80 токенов.")
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--tree", action="store_true")
    parser.add_argument("--width-policy", choices=tuple(TREE_POLICIES), default="8")
    parser.add_argument("--force-tree", action="store_true")
    for name in ("engine", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("context", "threads", "ubatch"):
        parser.add_argument("--" + name, type=int, required=True)
    try:
        args = parser.parse_args(argv)
        if args.force_tree:
            args.tree = True
        if args.tree and not args.draft:
            raise ValueError("Дереву требуется модель DFlash2.")
        args.engine, args.model = args.engine.resolve(strict=True), args.model.resolve(strict=True)
        report = dict(chip=os.getenv("VOLNA_CHIP"), memory_gib=os.getenv("VOLNA_RAM"), macos=platform.mac_ver()[0],
                      context=args.context, threads=args.threads, ubatch=args.ubatch, min_decode_ratio=MIN_RATIO,
                      status="error", runs=[], force_tree=args.force_tree, width_policy=args.width_policy)
        fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            try:
                for rep, modes in enumerate((("off", "wide"), ("wide", "off"))):
                    for mode in modes:
                        print(f"Wide · раунд {rep + 1}/2 · {mode}", flush=True)
                        report["runs"].append(block(args, mode, rep))
                if args.tree:
                    report["tree_runs"] = []
                    ratios = {}
                    try:
                        for rep, modes in enumerate((("off", "wide"), ("wide", "off"))):
                            for mode in modes:
                                print(f"Дерево · раунд {rep + 1}/2 · {mode}", flush=True)
                                report["tree_runs"].append(tree_block(args, mode, rep, ratios))
                    except Exception as error:
                        report["tree_error"] = str(error)
                        print(f"Дерево отключено. {error}", file=sys.stderr)
                reason = evaluate(report)
                report.update(status="stock" if reason else "selected", reason=reason)
            except (Exception, KeyboardInterrupt) as error:
                report["error"] = str(error) or "Проверка прервана"
                raise
            finally:
                json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
                out.write("\n")
        print(reason or "Ядра Волны выбраны для прошедших проверку режимов.")
        return 2 if reason else 0
    except (Exception, KeyboardInterrupt) as error:
        print(f"Проверка Wide остановлена. {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
