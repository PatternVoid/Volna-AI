"""Сравнить Original и три режима дерева на одинаковых изображениях и аудиозаписях."""
from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import re
from statistics import median
import sys
import tempfile
import time

if __package__:
    from . import app, gpu, m4, weight_labels
else:
    import app, gpu, m4, weight_labels


WIDTHS = {"greedy": None, "tree8": 8, "tree15": 15, "adaptive": 0}
GROUPS = {"image": "Изображения", "audio": "Аудио", "mixed": "Изображения и аудио"}


def display_mode(role):
    return "Original" if role == "greedy" else role


fingerprint = weight_labels.fingerprint


def load_cases(args, directory):
    if args.cases:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
    else:
        if __package__:
            from . import media_cases
        else:
            import media_cases
        cases = media_cases.cases(directory, args.family == "omni")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Нужен непустой список заданий")
    manifest = {}
    for case in cases:
        key, prompt, media = case["id"], case["prompt"], case["media"]
        if (not isinstance(key, str) or not key.strip() or key in manifest or "/" in key or "\\" in key
                or not isinstance(prompt, str) or not prompt.strip() or not isinstance(media, list)
                or not 1 <= len(media) <= 4
                or not all(isinstance(s, str) and Path(s).is_absolute() for s in media)):
            raise ValueError("Проверьте ID, текст и абсолютные пути к файлам заданий")
        paths = [Path(s) for s in media]
        if any(not path.is_file() for path in paths):
            raise ValueError("Ожидаются обычные файлы с изображениями или записями.")
        audios = sum(p.suffix.lower() in (".wav", ".flac", ".mp3") for p in paths)
        if audios and args.family != "omni":
            raise ValueError("Для заданий с аудио нужна модель Omni")
        images = len(paths) - audios
        group = "mixed" if images and audios else ("audio" if audios else "image")
        case.update(group=group, images=images, audios=audios, media_sha256=[fingerprint(p) for p in paths])
        manifest[key] = dict(group=group, prompt_sha256=sha256(prompt.encode()).hexdigest(),
                             media_sha256=case["media_sha256"])
    return cases, manifest


def same_input(a, b):
    return (a["prompt_ids"] == b["prompt_ids"] and a["prompt_tokens"] == b["prompt_tokens"]
            and a["media"].get("sha256") == b["media"].get("sha256")
            and all(a["media"][k] == b["media"][k] for k in ("positions", "images", "audios")))


def differences(row, reference):
    expected, actual = reference["tokens"], row["tokens"]
    inputs = same_input(row, reference)
    stop = row["stop"] == reference["stop"]
    if inputs and stop and expected == actual:
        return None
    i = next((i for i, pair in enumerate(zip(expected, actual)) if pair[0] != pair[1]), min(len(expected), len(actual)))
    return dict(id=row["id"], rep=row["rep"], input_match=inputs, stop_match=stop,
                first_diff_zero_based=i if expected != actual else None, expected=expected[i:i+1], actual=actual[i:i+1])


def check(row, case, args, cached):
    problems = []
    media = row["media"]
    ids, tail = row["tokens"], row["prompt_ids"]
    cap, total = row["cap"], row["prompt_tokens"]
    # Stop IDs vary between model families. Compare the exact final ID and
    # reason to the paired control instead of assuming the text archive EOS.
    if (not ids or not tail or not all(type(i) is int and 0 <= i < 128000 for i in ids + tail)
            or not 1 < len(ids) <= cap or row["stop"] not in ("limit", "eos")
            or (row["stop"] == "limit" and len(ids) != cap)):
        problems.append("tokens")
    if (not all(type(media[k]) is int for k in ("positions", "images", "audios"))
            or type(total) is not int or not 0 < media["positions"] <= total - len(tail)
            or total + cap > args.context or media["images"] != case["images"] or media["audios"] != case["audios"]):
        problems.append("media_shape")
    if media["gpu"] is not True:
        problems.append("media_gpu")
    if media.get("sha256") != case["media_sha256"]:
        problems.append("media_sha256")
    if media["cache_hit"] is not cached or (media["encode_ms"] == 0) != cached:
        problems.append("cache_hit")
    if (not 0 <= media["encode_ms"] <= row["ttft_ms"] < row["total_ms"] < math.inf
            or row["ttft_ms"] <= 0):
        problems.append("timing")
    if row["mode"] != "text" or type(row["replays"]) is not int or row["replays"] != 0:
        problems.append("mode")
    width = WIDTHS[row["role"]]
    try:
        stats = m4.block_stats([row], True)
        remaining = cap - 1
        for step in row["passes"]:
            if step["width"] > remaining:
                raise ValueError("Ширина превышает остаток ответа")
            remaining -= step["emitted"]
        if width is None:
            if row["tree"] is not False or row.get("draft_width") != 0:
                problems.append("greedy")
        elif row.get("tree_cost_ratio") != args.tree_cost_ratio or not m4.tree_passes_match(
                row, width, guard=getattr(args, "spark_guard", False), adaptive=getattr(args, "adaptive", False),
                spark_mix=getattr(args, "spark_mix", 0)):
            problems.append("policy")
    except (ValueError, KeyError, TypeError, ZeroDivisionError):
        problems.append("passes")
    else:
        if width is not None:
            tree = stats.get("tree")
            if (not tree or tree["invalid_passes"] or not tree["branching_passes"]
                    or (width and width not in tree["widths"])):
                problems.append("tree")
    return problems


def collect(args, cases, role, rep):
    config = copy(args)
    config.tree = role != "greedy"
    if not config.tree:
        config.draft = None
    rows, required = [], set()
    with tempfile.TemporaryFile() as log:
        with app.worker(config, metal="off", log=log) as generate:
            def request(case, cap, *, cache=False, refresh=False):
                start = time.monotonic_ns()
                row = generate(case["prompt"], 80 if config.tree else 1, cap, tree=config.tree, mode="text",
                               media=case["media"], draft_width=WIDTHS[role] if config.tree else 8,
                               tree_cost_ratio=args.tree_cost_ratio, cache_media=cache, refresh_media=refresh)
                end = time.monotonic_ns()
                row.pop("text", None)
                row.update(id=case["id"], group=case["group"], role=role, rep=rep, cap=cap,
                           start_ns=start, end_ns=end)
                required.update(f"tree{p['width']}" for p in row["passes"] if p["source"] == "tree")
                return row

            # Compile both encoders outside the measured requests. Leave
            # caching disabled so every measured pair starts on a miss.
            seen = set()
            for case in cases:
                kinds = {k for k in ("images", "audios") if case[k]}
                if kinds - seen:
                    warmup = request(case, min(24, args.cap))
                    if warmup["media"].get("sha256") != case["media_sha256"]:
                        raise ValueError("Контрольная сумма медиа изменилась при прогреве")
                    seen.update(kinds)
            for case in cases:
                cold = request(case, args.cap, cache=args.warm_media, refresh=args.warm_media)
                problems = check(cold, case, args, False)
                row = cold
                if args.warm_media:
                    row = request(case, args.cap, cache=True)
                    problems += check(row, case, args, True)
                    row["cold_ttft_ms"] = cold["ttft_ms"]
                    row["cold_total_ms"] = cold["total_ms"]
                    row["cache_difference"] = differences(row, cold)
                    if row["cache_difference"]:
                        problems.append("cache_ids")
                row["problems"] = sorted(set(problems))
                rows.append(row)
        log.seek(0)
        stderr = log.read()
        evidence = gpu.inspect_log(stderr)
    evidence["media_verified"] = (
        re.findall(rb"^VOLNA_MEDIA ready (\S+)$", stderr, re.MULTILINE) == [args.family.encode()]
        and bool(re.search(rb"^mtmd_backends: using MTL\d+ backend$", stderr, re.MULTILINE)))
    verified = (evidence["gpu_verified"] and evidence["media_verified"] and evidence["metal_log"]
                and evidence["dflash"] == config.tree
                and (not config.tree or evidence["feature_transport"] == "device")
                and required == set(evidence["kernels"]))
    return dict(role=role, rep=rep, required_kernels=sorted(required), mode_verified=verified, rows=rows, **evidence)


def summarize(report):
    runs = report["runs"]
    controls = {(r["rep"], r["id"]): r for run in runs if run["role"] == "greedy" for r in run["rows"]}
    device = next(run["gpu"] for run in runs if run["role"] == "greedy")
    summary = report["summary"] = {}
    mismatch = failed = False
    for group, label in GROUPS.items():
        if not any(r["group"] == group for r in controls.values()):
            continue
        items = summary[group] = {}
        for role in WIDTHS:
            processes = [run for run in runs if run["role"] == role]
            rows = [r for run in processes for r in run["rows"] if r["group"] == group]
            # Confirm that the greedy baseline itself is stable across rounds.
            refs = [controls[0 if role == "greedy" else r["rep"], r["id"]] for r in rows]
            diffs = [diff for r, ref in zip(rows, refs) if (diff := differences(r, ref))]
            mismatch |= bool(diffs) or any(r.get("cache_difference") for r in rows)
            ok = all(p["mode_verified"] and p["gpu"] == device for p in processes)
            ok &= not diffs and not any(r["problems"] for r in rows)
            if role != "greedy":
                ok &= items["greedy"]["verified"]
            failed |= not ok
            item = items[role] = dict(requests=len(rows), match_greedy=len(rows)-len(diffs),
                                      differences=diffs, verified=ok)
            if not any("passes" in r["problems"] for r in rows):
                item["by_source"] = m4.block_stats(rows, True)
            if not any("timing" in r["problems"] for r in rows):
                item.update(m4.stats(rows), median_encode_ms=median(r["media"]["encode_ms"] for r in rows))
            if ok and role != "greedy":
                paired = m4.compare_greedy(rows, controls, True)
                item["speedup"] = paired["speedup"]
                item["speedup"]["ttft"] = items["greedy"]["median_ttft_ms"] / item["median_ttft_ms"]
            result = (f"{item['decode_tps']:.1f} ток/с · TTFT {item['median_ttft_ms']:.1f} мс"
                      f" · всего {item['mean_total_ms']:.1f} мс" if ok else "без зачёта")
            if "speedup" in item:
                result += f" · {item['speedup']['decode']:.2f}× к Original по ток/с"
            print(f"{label} · {display_mode(role)} · совпало {item['match_greedy']}/{len(rows)} · {result}", flush=True)
    report["status"] = "mismatch" if mismatch else ("unverified" if failed else "complete")


def benchmark(args):
    if not 16 <= args.cap <= 1024 or not 0 < args.tree_cost_ratio < math.inf:
        raise ValueError("Нужны лимит 16–1024 токена и конечная положительная стоимость дерева")
    with tempfile.TemporaryDirectory() as directory:
        cases, manifest = load_cases(args, Path(directory))
        files = {name: fingerprint(getattr(args, name)) for name in ("engine", "model", "draft", "mmproj")}
        variant = weight_labels.identify(args.family, files["model"], getattr(args, "variant", None))
        print(f"Volna · {weight_labels.LABELS[variant]}")
        report = dict(status="incomplete", family=args.family, variant=variant,
                      llama_cpp="b13368", sha256=files, cases=manifest,
                      system=platform.system(), release=platform.release(), machine=platform.machine(),
                      context=args.context, threads=args.threads, ubatch=args.ubatch, rounds=args.rounds,
                      tree_cost_ratio=args.tree_cost_ratio, cap=args.cap, warm_media=args.warm_media,
                      widths=WIDTHS, runs=[])
        with args.output.open("x", encoding="utf-8") as out:
            try:
                for rep in range(args.rounds):
                    roles = list(WIDTHS)
                    if rep >= 2:
                        roles = roles[2:] + roles[:2]
                    if rep % 2:
                        roles.reverse()
                    offset = len(cases)//2 if rep >= 2 else 0
                    ordered = cases[offset:] + cases[:offset]
                    for role in roles:
                        print(f"Раунд {rep+1}/{args.rounds} · {display_mode(role)}", flush=True)
                        report["runs"].append(collect(args, ordered[::-1] if rep % 2 else ordered, role, rep))
                summarize(report)
            finally:
                json.dump(report, out, ensure_ascii=False, allow_nan=False)
    return report


def markdown_card(report):
    """Allow only aggregate results from a successful local run."""
    if report["status"] != "complete":
        raise ValueError("Для сводки нужно подтверждённое совпадение всех режимов.")
    gpu_name = report["runs"][0]["gpu"]
    if not re.fullmatch(r"Apple M[0-9]+(?: Pro| Max| Ultra)?", gpu_name):
        gpu_name = "Apple Silicon"
    family = {"vl": "VL", "omni": "Omni"}[report["family"]]
    weights = weight_labels.card_label(report, report["family"])
    cache = "cached" if report["warm_media"] else "recomputed"
    lines = [
        f"### Volna · LFM3-{family}-2B · {weights} · {gpu_name}",
        "",
        f"Metal · llama.cpp b13368 · {len(report['cases'])} inputs · {report['rounds']} round(s) · "
        f"{report['cap']} token cap · media features {cache} · adaptive cost ratio {report['tree_cost_ratio']:.3g}",
        "",
        "| Input | Mode | Decode tok/s | vs Original | TTFT ms | Total ms | ID matches |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        if group not in report["summary"]:
            continue
        for role in WIDTHS:
            item = report["summary"][group][role]
            n = item["requests"]
            if not item["verified"] or n != item["match_greedy"] or n <= 0:
                raise ValueError("Не подтверждены результаты.")
            ratio = "1.00×" if role == "greedy" else f"{item['speedup']['decode']:.2f}×"
            matches = "reference" if role == "greedy" else f"{n}/{n}"
            lines.append(f"| {group} | {display_mode(role)} | {item['decode_tps']:.1f} | {ratio} | "
                         f"{item['median_ttft_ms']:.1f} | {item['mean_total_ms']:.1f} | {matches} |")
    lines.extend(["", "Decode excludes the first token. TTFT is the median. Total is the mean including input "
                  "processing, excluding model load. ID matches measure agreement with Original on the same Mac.", ""])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("engine", "model", "draft", "mmproj", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cases", type=Path, help="Собственные задания. По токенам в отчёте можно восстановить текст.")
    parser.add_argument("--family", choices=("vl", "omni"), required=True)
    parser.add_argument("--variant", choices=("original", "heretic"), help="verify the expected target weights")
    parser.add_argument("--rounds", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--tree-cost-ratio", type=float, default=1.34)
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--warm-media", action="store_true")
    parser.add_argument("--card", action="store_true", help="Локальная Markdown-сводка для стандартных заданий.")
    parser.set_defaults(context=4096, threads=4, ubatch=512)
    args = parser.parse_args()
    if args.cases:
        if args.card:
            parser.error("--card доступен только для встроенных заданий.")
        print("Внимание! Отчёт сохраняет идентификаторы заданий, SHA-256 файлов и токены вопросов и ответов. "
              "По токенам можно восстановить текст. Не публикуйте отчёт с личными данными.", file=sys.stderr)
    report = benchmark(args)
    if args.card and report["status"] == "complete":
        path = args.output.with_suffix(".md")
        with path.open("x", encoding="utf-8") as file:
            file.write(markdown_card(report))
        print(f"Сводка без текстов и путей • {path}")
    return int(report["status"] != "complete")


if __name__ == "__main__":
    sys.exit(main())
