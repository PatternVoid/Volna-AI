"""Compare Wide to the M4 archive, with a paired local greedy control for free decoding."""
from collections import Counter
from copy import copy
from hashlib import sha256
from itertools import zip_longest
import json
import math
import os
import platform
from statistics import mean, median
import tempfile
import time

if __package__:
    from .gpu import TREE_KERNELS, TREE_WIDTHS, inspect_log
else:
    from gpu import TREE_KERNELS, TREE_WIDTHS, inspect_log


REVISION = "b305693a3f755067115fb492c928d9eb4b2a94d5"
HASHES = {
    "plan.json": "0b9107ff85c93984c3445d4fe539f6551e301d7134eeee2bddd99a97fe6cc438",
    "prompts.json": "eab8f3e1cde1776cc1021f57f2ffd4ee7b702b5b4e04e05c2782e81610fe81c4",
    "m4.jsonl": "52d6ded0acaec3df9e60229d53c1a914f414096b13588cfbef08d22e07352adb",
}
GROUPS = {"text": "Текст", "code": "Код", "calls": "Вызовы", "familiar": "Знакомые вызовы"}
EOS = 124900


def load(folder, name):
    content = (folder / name).read_bytes()
    if sha256(content).hexdigest() != HASHES[name]:
        raise ValueError(f"{name} · контрольная сумма отличается от опубликованной")
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in content.splitlines()]
    return json.loads(content)


def schedule(plan, cases):
    groups = plan["groups"]
    keys = [k for batch in zip_longest(*(groups[g] for g in GROUPS)) for k in batch if k]
    if len(keys) != 14 or len(cases) != 14 or set(keys) != set(cases):
        raise ValueError("Ожидалось 14 заданий")
    for name, case in cases.items():
        sig = sha256(str(case["tokens"]).encode()).hexdigest()
        if (not sig == case["input_hash"] == plan["inputs"][name] or name != case["id"] or
                name not in groups[case["group"]] or case["cap"] != plan["caps"][case["group"]]):
            raise ValueError(f"{name} · задание не соответствует плану")
    backwards = keys[::-1]
    return [keys, backwards, keys[7:] + keys[:7], backwards[7:] + backwards[:7]]


def validate(ids, row, limit):
    if (not 1 < len(ids) <= limit or EOS in ids[:-1] or (len(ids) < limit and ids[-1] != EOS)
            or not all(type(i) is int and i >= 0 for i in ids)):
        raise ValueError("Неверные выходные токены или преждевременная остановка")
    if not 0 < row["ttft_ms"] < row["total_ms"] < math.inf:
        raise ValueError("Неверное время генерации")


def request_mode(case):
    return case["group"] if case["group"] in ("text", "code") else "tools"


def required_kernels(args, rows):
    # A process logs each tree kernel once. Warm-up and short tails can use
    # different widths from the rest of the measured replies.
    policy = getattr(args, "policy", None) or {}
    required = {"wide80"} if args.metal == "wide" and not policy else set()
    for row in rows:
        mode = row["mode"]
        choice = policy.get(mode, {})
        # The tree convolution runs independently of optional projections.
        widths = {p["width"] for p in row["passes"] if p.get("source") == "tree"}
        required.update(f"tree{width}" for width in widths)
        if args.metal == "wide" and choice.get("custom"):
            if mode == "tools":
                required.add("wide80")
            elif choice.get("tree"):
                required.update("eight" if width == 8 else "tile" for width in widths)
            else:
                required.add("eight" if choice["width"] == 8 else "tile")
    return sorted(required)


def collect_process(args, worker, cases, report, rep, role, order):
    greedy = role == "greedy"
    if greedy:
        args = copy(args)
        args.draft, args.metal, args.policy = None, "off", {}
        order = [k for k in order if cases[k]["group"] in ("text", "code")]
    width = 1 if greedy else 80
    run = dict(rep=rep, role=role, metal=args.metal, width=width, order=order)
    report["processes"].append(run)
    target = report["greedy_rows"] if greedy else report["rows"]
    process_rows = []
    with tempfile.TemporaryFile() as log:
        with worker(args, metal=args.metal, log=log) as generate:
            for pos, key in enumerate(["flute", *order]):
                case = cases[key]
                cap = case["cap"] if pos else 24
                group = case["group"]
                mode = request_mode(case)
                options = dict(prompt_ids=case["tokens"])
                if hasattr(args, "draft") or getattr(args, "policy", None):
                    options["mode"] = mode
                start = time.monotonic_ns()
                row = generate(case["prompt"], width, cap, **options)
                end = time.monotonic_ns()
                validate(row["tokens"], row, cap)
                if (row["prompt_ids"] != case["tokens"] or
                        row["stop"] != ("eos" if row["tokens"][-1] == EOS else "limit")):
                    raise ValueError(f"{key} · неверный вход или причина остановки")
                row.update(id=key, rep=rep, group=group, role=role, cap=cap, mode=mode,
                           input_hash=case["input_hash"], start_ns=start, end_ns=end)
                process_rows.append(row)
                if not pos:
                    run["warmup"] = row
                elif rep < 0:
                    report["pilot"].append(row)
                else:
                    target.append(row)
        log.seek(0)
        run.update(inspect_log(log.read()))
    expected = run["required_kernels"] = required_kernels(args, process_rows)
    seen = set(run["kernels"])
    kernels_ok = seen == set(expected)
    if expected and args.metal == "wide":
        # Short tails may dispatch additional projection sizes.
        kernels_ok = set(expected) <= seen and not (seen - set(expected)).intersection(TREE_KERNELS)
    draft_ok = run.get("dflash", False) == bool(getattr(args, "draft", None))
    if os.environ.get("VOLNA_DRAFT_IDS") and run["dflash"]:
        draft_ok = draft_ok and 48000 <= (run.get("draft_vocab") or 0) < 128000
    run["mode_verified"] = run["gpu_verified"] and kernels_ok and draft_ok


def collect(args, worker, cases, report):
    print("Пробный запуск", flush=True)
    collect_process(args, worker, cases, report, -1, "wide", ["flute", "ru_09"])
    for rep, order in enumerate(report["schedule"]):
        roles = ["wide"]
        if report["protocol"]["paired"]:
            roles = ["greedy", "wide"] if rep % 2 else ["wide", "greedy"]
        for role in roles:
            label = "Wide · 14 запросов" if role == "wide" else "greedy · 8 запросов"
            print(f"Раунд {rep + 1}/4 · {label}", flush=True)
            collect_process(args, worker, cases, report, rep, role, order)
    report["mode_verified"] = all(p["mode_verified"] and p["gpu"] == report["processes"][0]["gpu"]
                                  for p in report["processes"])


def stats(rows):
    tokens = sum(len(r["tokens"] if "tokens" in r else r["ids"]) for r in rows)
    seconds = sum(r["total_ms"] - r["ttft_ms"] for r in rows) / 1000
    return dict(requests=len(rows), tokens=tokens, decode_tps=(tokens - len(rows)) / seconds,
                mean_total_ms=mean(r["total_ms"] for r in rows), median_ttft_ms=median(r["ttft_ms"] for r in rows),
                mean_wall_ms=mean((r["end_ns"] - r["start_ns"]) / 1e6 for r in rows))


def tree_passes_match(row, requested_width, *, guard=False, adaptive=False, spark_mix=0, spark_copy=0,
                      omni_next=False):
    """Check the actual verification widths against the selected policy."""
    if (row.get("tree") is not True or type(requested_width) is not int
            or requested_width not in (0, *TREE_WIDTHS) or type(row.get("draft_width")) is not int
            or row["draft_width"] != requested_width):
        return False
    # The first generated token comes from prefill. Early EOS does not
    # shorten the available capacity before the step that produced it.
    if omni_next and type(row.get("cap")) is not int:
        return False
    remaining = row["cap"] - 1 if "cap" in row else None
    seen = False
    if row.get("spark_guard", False) is not guard or (guard and requested_width != 8):
        return False
    if (type(spark_mix) is not int or spark_mix not in (0, 1, 2)
            or type(row.get("spark_mix", 0)) is not int or row.get("spark_mix", 0) != spark_mix):
        return False
    coverage = row.get("spark_coverage", "")
    if (type(spark_copy) is not int or not 0 <= spark_copy <= 5
            or type(row.get("spark_copy", 0)) is not int or row.get("spark_copy", 0) != spark_copy
            or (spark_copy and spark_mix != 2)):
        return False
    omni = dict(probes=0, hits=0, gap_probes=0, gap_hits=0, retired=0)
    if type(omni_next) is not bool or omni_next != ("omni_next" in row):
        return False
    if omni_next and (spark_copy != 2 or row.get("mode", "text") != "text"
                      or remaining is None or remaining < 0 or not isinstance(row["omni_next"], dict)
                      or set(row["omni_next"]) != set(omni)
                      or any(type(v) is not int for v in row["omni_next"].values())):
        return False
    if spark_mix:
        if (not guard or not adaptive or not isinstance(coverage, str) or not coverage
                or set(coverage) - {"0", "1"} or len(coverage) != len(row.get("tokens", []))):
            return False
    elif "spark_coverage" in row:
        return False
    cost = row.get("adaptive_cost")
    if adaptive:
        if requested_width != 8 or type(cost) not in (int,float) or not 1 < cost <= 2:
            return False
    elif cost is not None:
        return False
    checked = hits = 0
    retired = False
    emitted = 1
    copy_limit = 8
    for step in row["passes"]:
        if (omni_next and not retired and remaining > 1 and checked and 2*hits <= checked
                and emitted >= 8 and coverage[emitted-8:emitted].count("1") <= 2):
            retired = True
            omni["retired"] = emitted
        pause = spark_mix and checked and "0" in coverage[max(0, emitted-spark_mix):emitted]
        if "omni_gap" in step and (not omni_next or step["omni_gap"] is not True
                                   or step["source"] != "lookup" or not (retired or pause)):
            return False
        if spark_copy and step["source"] == "lookup":
            w, count = step["width"], step["emitted"]
            if (type(w) is not int or not 2 <= w <= copy_limit or type(count) is not int
                    or type(step.get("accepted")) is not int or not 1 <= count == step["accepted"]+1 <= w
                    or (remaining is not None and w > remaining)
                    or (not (retired or pause) and remaining is not None and w < min(remaining,8))):
                return False
            if omni_next and (retired or pause):
                omni["probes"] += 1
                omni["hits"] += step["accepted"]
                if step.get("omni_gap"):
                    if emitted < 4 or w > 4 or (omni["gap_probes"] >= 3 and 2*omni["gap_hits"] < omni["gap_probes"]):
                        return False
                    omni["gap_probes"] += 1
                    omni["gap_hits"] += step["accepted"]
        elif retired or pause:
            if (step["source"] != "greedy" or step["width"] != 1
                    or step["emitted"] != 1 or step.get("accepted") != 0):
                return False
        elif step["source"] == "tree":
            width = step["width"]
            if type(width) is not int or width not in TREE_WIDTHS:
                return False
            if remaining is not None and width > remaining:
                return False
            if requested_width == 8 and width != 8 and not (adaptive and checked >= 3 and hits >= checked):
                return False
            if requested_width == 15 and width != 15 and (remaining is None or remaining >= 15):
                return False
            seen = True
            if guard or adaptive:
                if type(step.get("accepted")) is not int or not 0 <= step["accepted"] < width:
                    return False
                checked += 1
                hits += step["accepted"]
                retired = ((checked == 6 and hits <= 3) or (checked in (12,24) and 4*hits <= 3*checked)
                           if adaptive else checked in (12,24) and 3*hits <= 2*checked)
        elif remaining is not None and remaining >= 8 and step["source"] != "lookup":
            return False
        if spark_copy:
            copy_limit = (min(2*step["width"],32) if step["source"] == "lookup"
                          and step["width"] >= 8 and step["emitted"] == step["width"] else 8)
        if remaining is not None:
            remaining -= step["emitted"]
        emitted += step["emitted"]
    # Only prefill or a short tail can legitimately finish before the first
    # verification tree. The timing benchmark still requires a branching pass.
    short = bool(spark_copy and (emitted == 1 or (row.get("cap") or 9) <= 8))
    return ((seen or short) and (not spark_mix or emitted == len(coverage))
            and (not omni_next or (remaining >= 0 and row["omni_next"] == omni)))


def tree_stats(blocks):
    # A path starts at the pending token. Each further vertex is one accepted
    # edge, even if the target also emitted a correction at the end of the pass.
    paths = Counter()
    invalid = branching = alternative_edges = alternative_passes = accepted = 0
    for p in blocks:
        width, parents, path = p["width"], p.get("parents"), p.get("path")
        if (type(width) is not int or width not in TREE_WIDTHS or not isinstance(parents, list) or len(parents) != width
                or not all(type(i) is int for i in parents) or parents[0] != -1
                or any(not 0 <= parents[i] < i for i in range(1, width))
                or not isinstance(path, list) or not path or len(path) != p["emitted"] or path[0] != 0
                or not all(type(i) is int and 0 <= i < width for i in path)
                or any(parents[b] != a for a, b in zip(path, path[1:]))):
            invalid += 1
            continue
        first = {}
        for child, parent in enumerate(parents[1:], 1):
            first.setdefault(parent, child)
        alternatives = sum(first[a] != b for a, b in zip(path, path[1:]))
        branching += len(first) < width - 1
        alternative_edges += alternatives
        alternative_passes += alternatives > 0
        accepted += len(path) - 1
        paths["-".join(map(str, path))] += 1
    n = len(blocks)
    return dict(invalid_passes=invalid, paths=dict(paths), accepted=accepted,
                accepted_per_pass=accepted / n, branching_passes=branching, branching_fraction=branching / n,
                alternative_edges=alternative_edges, alternative_passes=alternative_passes)


def block_stats(rows, paired):
    # Each target pass also emits one boundary token. It is not a draft proposal.
    by_source = {}
    for row in rows:
        if sum(p["emitted"] for p in row["passes"]) != len(row["tokens"]) - 1:
            raise ValueError(f"{row['id']} · число токенов расходится с журналом проходов")
        for p in row["passes"]:
            source = p["source"] if paired else p.get("source", "unlabeled")
            if ((paired and source not in ("schema", "lookup", "greedy", "dflash", "tree")) or
                    (source == "tree" and (not paired or row["mode"] == "tools")) or
                    (paired and row["mode"] == "tools" and source in ("lookup", "dflash")) or
                    (paired and row["mode"] != "tools" and source == "schema") or
                    (row["role"] == "greedy" and (source != "greedy" or p["width"] != 1)) or
                    not all(type(p[k]) is int for k in ("emitted", "accepted", "width")) or
                    not 1 <= p["emitted"] == p["accepted"] + 1 <= p["width"] <= 80 or
                    not 0 <= p["elapsed_ms"] < math.inf or not 0 <= p.get("draft_ms", 0) < math.inf):
                raise ValueError(f"{row['id']} · неверные данные прохода")
            if "candidate_ms" in p or "cache_ms" in p:
                candidate, cache = p.get("candidate_ms", -1), p.get("cache_ms", -1)
                if (not 0 <= candidate < math.inf or not 0 <= cache < math.inf or
                        not math.isclose(candidate + cache, p.get("draft_ms", -1), abs_tol=1e-6)):
                    raise ValueError(f"{row['id']} · некорректное время предложений или кэша")
            by_source.setdefault(source, []).append(p)
    result = {}
    for source, blocks in by_source.items():
        proposed = sum(p["width"] - 1 for p in blocks)
        counts = tree_stats(blocks) if source == "tree" else {"accepted": sum(p["accepted"] for p in blocks)}
        emitted = sum(p["emitted"] for p in blocks)
        result[source] = dict(
            passes=len(blocks), widths=dict(Counter(p["width"] for p in blocks)),
            proposed=proposed, acceptance=counts["accepted"] / proposed if proposed else None,
            emitted=emitted, tokens_per_pass=emitted / len(blocks),
            mean_elapsed_ms=mean(p["elapsed_ms"] for p in blocks),
            median_elapsed_ms=median(p["elapsed_ms"] for p in blocks),
            median_pass_ms=median(p["elapsed_ms"] + p.get("draft_ms", 0) for p in blocks),
            draft_ms=sum(p.get("draft_ms", 0) for p in blocks), **counts)
        if source == "tree":
            per_width = result[source]["by_width"] = {}
            for width in sorted(result[source]["widths"]):
                subset = [p for p in blocks if p["width"] == width]
                tokens = sum(p["emitted"] for p in subset)
                cost = sum(p["elapsed_ms"] + p.get("draft_ms", 0) for p in subset)
                per_width[width] = dict(passes=len(subset), emitted=tokens, tokens_per_pass=tokens / len(subset),
                                        mean_pass_ms=cost / len(subset), ms_per_token=cost / tokens)
        if all("candidate_ms" in p for p in blocks):
            result[source].update(candidate_ms=sum(p["candidate_ms"] for p in blocks),
                                  verify_ms=sum(p["elapsed_ms"] for p in blocks),
                                  cache_ms=sum(p["cache_ms"] for p in blocks))
    return result


def compare_greedy(rows, controls, verified):
    baseline = [controls[r["rep"], r["id"]] for r in rows]
    for row, control in zip(rows, baseline):
        if row["prompt_ids"] != control["prompt_ids"]:
            raise ValueError(f"{row['id']} · разные входные токены Wide и greedy")
        row["match_greedy"] = row["tokens"] == control["tokens"]
    count = sum(r["match_greedy"] for r in rows)
    wide, greedy = stats(rows), stats(baseline)
    greedy["by_source"] = block_stats(baseline, True)
    comparison = dict(greedy=greedy, match_greedy=count, greedy_exact=count == len(rows))
    if verified and count == len(rows):
        # Show the spread across whole paired rounds. Repeating the same
        # prompts does not create independent samples of new tasks.
        ratios = []
        for rep in sorted({r["rep"] for r in rows}):
            run = stats([r for r in rows if r["rep"] == rep])
            control = stats([r for r in baseline if r["rep"] == rep])
            ratios.append(run["decode_tps"] / control["decode_tps"])
        comparison["speedup"] = dict(decode=wide["decode_tps"] / greedy["decode_tps"],
                                     decode_by_round=ratios, faster_rounds=sum(r > 1 for r in ratios),
                                     total=greedy["mean_total_ms"] / wide["mean_total_ms"])
    return comparison


def analyze(report, archive):
    reference = {(r["rep"], r["id"], r["mode"]): r for r in archive}
    for row in report["rows"]:
        for mode in ("gguf", "tasor"):
            target = reference[row["rep"], row["id"], mode]
            if target["input_hash"] != row["input_hash"] or target["prompt_n"] != len(row["prompt_ids"]):
                raise ValueError(f"{row['id']} · несовпадение с входом из архива")
            validate(target["ids"], target, row["cap"])
            row["match_" + mode] = row["tokens"] == target["ids"]
    paired = report["protocol"]["paired"]
    controls = {(r["rep"], r["id"]): r for r in report["greedy_rows"]}
    summary = {}
    for group in GROUPS:
        rows = [r for r in report["rows"] if r["group"] == group]
        local = stats(rows)
        local["by_source"] = block_stats(rows, paired)
        local["replays"] = sum(r.get("replays", 0) for r in rows)
        blocks = [p for r in rows for p in r["passes"] if p["width"] == 80]
        local["blocks80"] = len(blocks)
        local["emitted80"] = sum(p["emitted"] == 80 for p in blocks)
        local["median_block80_ms"] = median(p["elapsed_ms"] for p in blocks) if blocks else None
        item = summary[group] = dict(wide=local)
        verified = report["mode_verified"]
        if group in ("text", "code"):
            choice = report["policy"].get(group, {})
            tree = local["by_source"].get("tree")
            item["tree_requested"] = bool(choice.get("tree"))
            # A linear run is useful as a control, never as evidence for the tree.
            item["tree_verified"] = (verified and item["tree_requested"] and choice.get("verified") is True
                                     and tree is not None and not tree["invalid_passes"]
                                     and tree["branching_passes"] > 0 and local["replays"] == 0
                                     and (choice.get("width") == 0 or choice.get("width") in tree["widths"])
                                     and report["protocol"]["tree"]
                                     and report["device"].get("tree") is True
                                     and all(tree_passes_match(r, choice.get("width")) for r in rows))
            verified = verified and item["tree_verified"]
            if paired:
                item.update(compare_greedy(rows, controls, verified))
        for mode in ("gguf", "tasor"):
            item[mode] = stats([reference[r["rep"], r["id"], mode] for r in rows])
            item["match_" + mode] = sum(r["match_" + mode] for r in rows)
        target = item["tasor"]
        item["decode_met"] = local["decode_tps"] >= target["decode_tps"]
        item["latency_met"] = local["mean_total_ms"] <= target["mean_total_ms"]
        if "greedy_exact" in item:
            passes = sum(s["passes"] for s in local["by_source"].values())
            local["tokens_per_pass"] = (local["tokens"] - local["requests"]) / passes
            local["mean_pass_ms"] = 1000 * local["tokens_per_pass"] / local["decode_tps"]
            local["pass_budget_ms"] = 1000 * local["tokens_per_pass"] / target["decode_tps"]
            item["both_with_local_ids"] = (verified and item["greedy_exact"]
                                           and item["decode_met"] and item["latency_met"])
        item["both_with_exact_ids"] = (verified and item.get("greedy_exact", True)
                                       and item["match_tasor"] == len(rows) and item["decode_met"] and item["latency_met"])
    report["summary"] = summary
    if paired:
        free = [r for r in report["rows"] if r["group"] in ("text", "code")]
        trees_ok = all(summary[g]["tree_verified"] for g in ("text", "code"))
        both = compare_greedy(free, controls, report["mode_verified"] and trees_ok)
        both["wide"] = dict(stats(free), by_source=block_stats(free, True))
        both["targets_with_local_ids"] = all(summary[g]["both_with_local_ids"] for g in ("text", "code"))
        report["free"] = both
    report["calls_exact"] = all(summary[g]["match_tasor"] == summary[g]["wide"]["requests"]
                                for g in ("calls", "familiar"))
    report["structured_targets_met"] = all(summary[g]["both_with_exact_ids"] for g in ("calls", "familiar"))
    report["all_targets_met"] = all(item["both_with_exact_ids"] for item in summary.values())


def show(report):
    print("Wide на этом Mac / архив TASOR на Mac mini M4 с 16 ГБ")
    print("У Wide веса GGUF, у TASOR — MLX. Скорость указана после первого токена.")
    device = report["processes"][0]
    names = sorted({k for run in report["processes"] if run["rep"] >= 0 for k in run["kernels"]})
    mode = "ядра Волны " + ", ".join(names) if names else "штатные ядра"
    print(f"{device['gpu'] or 'GPU не определён'} · {mode} · слои на GPU {device['gpu_layers']}/{device['total_layers']}")
    if not report["mode_verified"]:
        print("Не подтверждён GPU, режим Metal или загрузка DFlash2. Результат не засчитан.")
    elif not names:
        print("Тест прошёл на штатном Metal. Ускорение от ядра Wide80 не подтверждено.")
    for group, r in report["summary"].items():
        a, b = r["wide"], r["tasor"]
        n = a["requests"]
        print(f"\n{GROUPS[group]} · точные совпадения ID с GGUF {r['match_gguf']}/{n}, с TASOR {r['match_tasor']}/{n}")
        print(f"  Скорость {a['decode_tps']:.2f} / {b['decode_tps']:.2f} ток/с · "
              f"среднее время {a['mean_total_ms']:.1f} / {b['mean_total_ms']:.1f} мс")
        print(f"  Медиана до первого токена {a['median_ttft_ms']:.1f} / {b['median_ttft_ms']:.1f} мс")
        if not r.get("tree_verified", True):
            print("  Дерево отключено или не прошло проверку. Ускорение не засчитано.")
        if "greedy" in r:
            control = r["greedy"]
            print(f"  В среднем {a['tokens_per_pass']:.2f} токена за {a['mean_pass_ms']:.2f} мс. "
                  f"Для скорости TASOR при такой выдаче нужно до {a['pass_budget_ms']:.2f} мс за проход.")
            print(f"  На этом Mac greedy дал {control['decode_tps']:.2f} ток/с и "
                  f"{control['mean_total_ms']:.1f} мс · точные совпадения ID {r['match_greedy']}/{n}")
            if "speedup" in r:
                print(f"  Относительно greedy · скорость {r['speedup']['decode']:.3f}× · "
                      f"время greedy / Wide {r['speedup']['total']:.3f}×")
                ratios = r["speedup"].get("decode_by_round")
                if ratios:
                    print(f"  По раундам · скорость от {min(ratios):.3f}× до {max(ratios):.3f}× · "
                          f"быстрее greedy в {r['speedup']['faster_rounds']}/{len(ratios)}")
            else:
                print("  Сопоставимость запусков не подтверждена. Отношения скоростей не рассчитаны.")
            for key, label in (("dflash", "DFlash2"), ("lookup", "Поиск повторов")):
                source = a["by_source"].get(key)
                if not source:
                    print(f"  {label} · проходов нет")
                    continue
                rate = f"{source['acceptance']:.1%}" if source["acceptance"] is not None else "нет предложений"
                print(f"  {label} · проходов {source['passes']} · принято "
                      f"{source['accepted']}/{source['proposed']} ({rate}) · {source['tokens_per_pass']:.2f} токена за проход · "
                      f"медиана прохода {source['median_pass_ms']:.2f} мс")
            tree = a["by_source"].get("tree")
            if tree:
                for width, details in tree.get("by_width", {}).items():
                    print(f"  Дерево на {width} позиций · {details['passes']} проходов · "
                          f"{details['tokens_per_pass']:.2f} токена за проход · {details['ms_per_token']:.3f} мс/токен")
                if "candidate_ms" in tree:
                    n_passes = tree["passes"]
                    print(f"  Среднее за проход дерева · кандидаты {tree['candidate_ms']/n_passes:.3f} мс · "
                          f"проверка {tree['verify_ms']/n_passes:.3f} мс · кэш {tree['cache_ms']/n_passes:.3f} мс")
                print(f"  Дерево DFlash2 · проходов {tree['passes']} · принято {tree['accepted']} токенов "
                      f"({tree['accepted_per_pass']:.2f} за проход) · медиана прохода {tree['median_pass_ms']:.2f} мс")
                print(f"  С развилками {tree['branching_fraction']:.1%} проходов · "
                      f"переходов на альтернативную ветвь {tree['alternative_edges']} · "
                      f"некорректных путей {tree['invalid_passes']}")
        if a["blocks80"]:
            print(f"  Проходы с выдачей всех 80 токенов — {a['emitted80']}/{a['blocks80']} · "
                  f"медиана проверки блока из 80 позиций {a['median_block80_ms']:.1f} мс")
        if r["match_tasor"] < n:
            print("  Ответы различаются. Сравнение чисел справочное." if group in ("text", "code")
                  else "  Вызовы не совпали полностью с TASOR. Результат не засчитан.")
        print(f"  Скорость не ниже архивной — {'да' if r['decode_met'] else 'нет'}. "
              f"Время не больше архивного — {'да' if r['latency_met'] else 'нет'}.")
        if r["both_with_exact_ids"]:
            print("  Оба ориентира достигнуты при полном совпадении выходных ID.")
    if "free" in report:
        free = report["free"]
        print(f"\nТекст и код · совпадения с локальным greedy {free['match_greedy']}/{free['wide']['requests']}")
        print("  Обе цели по скорости и времени при совпадении с локальной LFM3 — " +
              ("достигнуты" if free["targets_with_local_ids"] else "не подтверждены"))
        if "speedup" in free:
            print(f"  Скорость относительно greedy {free['speedup']['decode']:.3f}× · "
                  f"время greedy / Wide {free['speedup']['total']:.3f}×")
    print("\nСравнение с TASOR при совпадении всех токенов")
    for field, name in (("structured_targets_met", "Обе группы вызовов"), ("all_targets_met", "Все четыре группы")):
        print(f"{name} — {'цель достигнута' if report[field] else 'результат не подтверждён'}")


def benchmark(args, info, worker):
    plan = load(args.lab, "plan.json")
    cases = load(args.lab, "prompts.json")
    if args.context != plan["context"]:
        raise ValueError("Размер контекста не совпадает с планом M4")
    protocol = dict(seed=plan["seed"], seed_used=False, temperature=0, sampling="greedy",
                    context=args.context, threads=args.threads, ubatch=args.ubatch,
                    width=80, eos=EOS, prefix_cache=False, paired=bool(getattr(args, "draft", None)),
                    tree=bool(getattr(args, "tree", False)))
    report = dict(device=info, macos=platform.mac_ver()[0], revision=REVISION, sha256=HASHES,
                  metal=args.metal, policy=getattr(args, "policy", None) or {}, protocol=protocol,
                  schedule=schedule(plan, cases), processes=[], pilot=[], rows=[], greedy_rows=[], status="incomplete")
    fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        try:
            collect(args, worker, cases, report)
            # The archived answers are opened only when every local generation has finished.
            analyze(report, load(args.lab, "m4.jsonl"))
            report["status"] = "complete"
        except (Exception, KeyboardInterrupt) as error:
            report["error"] = str(error) or "Проверка прервана"
            raise
        finally:
            json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
    show(report)
    print(f"Отчёт — {args.output}")
    return report
