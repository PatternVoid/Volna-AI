"""Парные измерения LFM3 в Linux x86-64 на одних и тех же входах."""
from argparse import ArgumentParser
from copy import copy
import json
import os
from pathlib import Path
import platform
import re
from statistics import mean
import sys
import tempfile

if __package__:
    from . import app, gpu, m4, weight_labels
else:
    import app, gpu, m4, weight_labels


LINEAR_WIDTHS = {"linear": 8, "linear4": 4}


def display_mode(role):
    return "Original" if role == "greedy" else role


def head4_eligible(role, source, width):
    # Never credit an unrelated lookup, schema or linear tail to a tree.
    if role == "tree":
        return source == "tree" and width == 8
    return source == "dflash" and width == LINEAR_WIDTHS.get(role)


def cpu_info(threads):
    """Report only CPU properties visible to this process, without a host identifier."""
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    try:
        data = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        data = ""
    models, flags = set(), []
    for block in data.split("\n\n"):
        fields = {k.strip(): v.strip() for line in block.splitlines() if ":" in line
                  for k, v in [line.split(":", 1)]}
        cpu = fields.get("processor", "")
        if not cpu.isdigit() or (affinity is not None and int(cpu) not in affinity):
            continue
        if fields.get("model name"):
            models.add(fields["model name"])
        flags.append(set(fields.get("flags", "").split()))
    # The scheduler can move a thread to any allowed core. These are the
    # common advertised extensions, not a claim that ggml dispatched them.
    common = set.intersection(*flags) if flags else set()
    isa = sorted("sse3" if f == "pni" else f for f in common
                 if f.startswith(("sse", "avx", "amx_")) or f in ("pni", "ssse3", "fma", "f16c", "bmi1", "bmi2"))
    return dict(model=" / ".join(sorted(models)) or None, isa=isa, affinity=affinity, threads=threads,
                logical_cpus=os.cpu_count(), machine=platform.machine(), system=platform.system())


def cpu_evidence(stderr, role, rows, head4, shortlist, vnni="0"):
    """Check the requested dispatch against the worker log and measured shapes."""
    info = gpu.inspect_log(stderr)
    lines = stderr.splitlines()
    head_lines = [line for line in lines if line.startswith(b"VOLNA_CPU_HEAD4")]
    vocab_lines = [line for line in lines if line.startswith(b"VOLNA_DRAFT_IDS")]
    marker = re.fullmatch(rb"VOLNA_CPU_HEAD4 active mode=(1|check) isa=(avx2|avx512-vnni)",
                          head_lines[0]) if len(head_lines) == 1 else None
    mode = marker[1].decode() if marker else None
    isa = marker[2].decode() if marker else None
    # The dispatch logs once per process, including warmup. A 15-row
    # verification itself never qualifies. Its shorter tail sometimes does.
    eligible = sum(head4_eligible(role, p["source"], p["width"]) for row in rows for p in row["passes"])
    want_head = role != "greedy" and head4 != "0"
    want_vocab = role != "greedy" and shortlist
    head_ok = (mode == head4 and eligible > 0) if want_head else not head_lines
    vocab_ok = (len(vocab_lines) == 1 and 48000 <= (info["draft_vocab"] or 0) < 128000
                if want_vocab else not vocab_lines)
    vnni_lines = [line for line in lines if line.startswith(b"VOLNA_CPU_VNNI")]
    vnni_requested = role != "greedy" and vnni != "0"
    vnni_verified = (vnni_requested and len(vnni_lines) == 1 and
                     re.fullmatch(rb"VOLNA_CPU_VNNI active mode=" + vnni.encode() + rb" m=[2-8]", vnni_lines[0]) is not None)
    info.update(vnni_requested=vnni_requested, vnni_verified=vnni_verified)
    info.update(head4_mode=mode, head4_isa=isa, head4_eligible_passes=eligible,
                head4_requested=want_head, head4_verified=want_head and head_ok,
                shortlist_requested=want_vocab, shortlist_verified=want_vocab and vocab_ok,
                mode_verified=head_ok and vocab_ok and (vnni_verified if vnni_requested else not vnni_lines))
    return info


def run(args, cases, role, rep, order):
    config = copy(args)
    if role == "greedy":
        config.draft = None
    config.tree = role == "tree"
    width = args.draft_width if config.tree else LINEAR_WIDTHS.get(role, 8)
    rows = []
    with tempfile.TemporaryFile() as log:
        with app.worker(config, log=log) as generate:
            if args.action != "map":
                warm = cases["flute"]
                generate(warm["prompt"], 1 if role == "greedy" else 80, 24,
                         prompt_ids=warm["tokens"], mode="text", draft_width=width, tree=config.tree)
            for key in order:
                case = cases[key]
                mode = m4.request_mode(case)
                is_tree = config.tree and mode != "tools"
                row = generate(case["prompt"], 1 if role == "greedy" else 80, case["cap"],
                               prompt_ids=case["tokens"], mode=mode, draft_width=width if mode != "tools" else 8,
                               tree=is_tree,
                               trace=args.action == "map")
                row.update(id=key, group=case["group"], role=role, rep=rep, cap=case["cap"])
                m4.validate(row["tokens"], row, case["cap"])
                if (row["prompt_ids"] != case["tokens"] or row["tree"] is not is_tree
                        or row["mode"] != mode or row["stop"] not in ("limit", "eos")):
                    raise ValueError(f"{key} · ошибка входа или режима")
                stats = m4.block_stats([row], True)
                if (row["replays"] or (is_tree and (stats.get("tree", {}).get("invalid_passes", 1)
                                                    or not m4.tree_passes_match(row, width)))
                        or (not is_tree and "tree" in stats)):
                    raise ValueError(f"{key} · ошибка пути или повтор префикса")
                if role in LINEAR_WIDTHS and mode != "tools":
                    widths = stats.get("dflash", {}).get("widths", {})
                    if not widths or max(widths) > width or row["draft_width"] != width:
                        raise ValueError(f"{key} · не подтверждён линейный режим DFlash2")
                if mode == "tools" and role != "greedy" and 80 not in stats.get("schema", {}).get("widths", {}):
                    raise ValueError(f"{key} · не было блока Wide80")
                print(f"{rep+1} · {display_mode(role)} · {key} · {len(row['tokens'])} ID · {row['decode_tps']:.2f} ток/с"
                      f" · {row['total_ms']:.1f} мс", flush=True)
                rows.append(row)
        log.seek(0)
        device = cpu_evidence(log.read(), role, rows, args.head4, args.shortlist, args.vnni)
    if args.backend == "cuda" and not device["gpu_verified"]:
        raise ValueError("Не подтверждена выгрузка всех слоёв на GPU")
    if args.backend == "cpu" and (device["gpu"] or device["gpu_layers"] or device["metal_log"]):
        raise ValueError("Обнаружена активность GPU в измерении CPU")
    if device["dflash"] != (role != "greedy"):
        raise ValueError("Журнал DFlash2 не соответствует режиму")
    if args.head4 != "0" and role != "greedy":
        print(f"{display_mode(role)} · head4 {device['head4_mode'] or 'нет маркера'} · ISA {device['head4_isa'] or '—'}"
              f" · подходящих проходов в замерах {device['head4_eligible_passes']}")
    if args.shortlist and role != "greedy":
        print(f"{display_mode(role)} · словарь DFlash2 · {device['draft_vocab'] or 'нет маркера'}")
    if not device["mode_verified"]:
        print(f"{display_mode(role)} · применение запрошенных настроек не подтверждено")
    return dict(rep=rep, role=role, rows=rows, **device)


def rates(rows):
    # Prefill already produced one token per request. Pool tokens and
    # elapsed seconds, since answer lengths can vary across tasks.
    seconds = sum(r["total_ms"] - r["ttft_ms"] for r in rows) / 1000
    return dict(decode_tps=sum(len(r["tokens"])-1 for r in rows) / seconds,
                mean_total_ms=mean(r["total_ms"] for r in rows))


def compare(runs):
    pairs = {}
    for run in runs:
        keys = pairs.setdefault(run["role"], set())
        for row in run["rows"]:
            key = (run["rep"], row["id"])
            if key in keys or row["rep"] != run["rep"] or row["role"] != run["role"]:
                raise ValueError("Повтор задания или неверная привязка раунда")
            keys.add(key)
    if not pairs.get("greedy") or any(keys != pairs["greedy"] for keys in pairs.values()):
        raise ValueError("Для сравнения нужны одинаковые задания и раунды")
    reference = {(run["rep"], r["id"]): r for run in runs if run["role"] == "greedy" for r in run["rows"]}
    summary = {}
    for role in ("greedy", "tree", *LINEAR_WIDTHS):
        for group in m4.GROUPS:
            rows = [r for run in runs if run["role"] == role for r in run["rows"] if r["group"] == group]
            if not rows:
                continue
            differences = []
            for r in rows:
                ref = reference[r["rep"], r["id"]]
                if r["group"] != ref["group"] or r.get("prompt_ids") != ref.get("prompt_ids"):
                    raise ValueError("Различаются группы или входные ID")
                valid_stop = r["stop"] == ("eos" if r["tokens"][-1] == m4.EOS else "limit")
                if ref["tokens"] != r["tokens"] or ref["stop"] != r["stop"] or not valid_stop:
                    first = next((i for i, (x, y) in enumerate(zip(ref["tokens"], r["tokens"])) if x != y),
                                 min(len(ref["tokens"]), len(r["tokens"])))
                    differences.append(dict(id=r["id"], rep=r["rep"], greedy_stop=ref["stop"], actual_stop=r["stop"],
                                            first_diff_zero_based=first if ref["tokens"] != r["tokens"] else None,
                                            greedy=ref["tokens"][first:first+1], actual=r["tokens"][first:first+1]))
            rounds = [rates([r for r in rows if r["rep"] == rep]) for rep in sorted({r["rep"] for r in rows})]
            summary.setdefault(group, {})[role] = dict(
                requests=len(rows), match_greedy=len(rows)-len(differences), differences=differences,
                **rates(rows), rounds=rounds, by_source=m4.block_stats(rows, True))
    return summary


def summarize(report):
    summary = report["summary"] = compare(report["runs"])
    mismatch = any(s["differences"] for g in summary.values() for s in g.values())
    verified = all(run["mode_verified"] for run in report["runs"])
    report["status"] = "mismatch" if mismatch else ("complete" if verified else "unverified")
    cpu = report["cpu"]
    linux_cpu = (report["backend"] == "cpu" and cpu["system"] == "Linux"
                 and cpu["machine"].lower() in ("x86_64", "amd64"))
    # uname may report x86_64 under emulation. Mode verification covers
    # worker settings only and cannot establish native hardware execution.
    report["mode_verified"] = linux_cpu and verified
    report["timing_diagnostic"] = (mismatch or not report["mode_verified"] or report["diagnostic"]
                                   or report["action"] == "map" or report["head4"] == "check" or report.get("vnni") == "check")
    if report["timing_diagnostic"]:
        print("Время справочное. Коэффициенты не рассчитаны.")
    for group, items in summary.items():
        base = items["greedy"]
        for role, item in items.items():
            ratio = ""
            if role != "greedy" and report["head4"] != "0":
                item["head4_eligible_passes"] = sum(n for source, stats in item["by_source"].items()
                                                    for w, n in stats["widths"].items() if head4_eligible(role, source, w))
            no_draft = role != "greedy" and not ({"tree", "dflash"} & item["by_source"].keys())
            tools = group in ("calls", "familiar")
            # Wide80 never uses draft proposals. Attribute its own verified
            # times only to schema decoding, independent of the draft flags.
            if tools and role != "greedy":
                item["mode"] = "Wide80"
            item["timing_diagnostic"] = (report["timing_diagnostic"] or
                                         (not tools and (item.get("head4_eligible_passes") == 0 or
                                                         (report["shortlist"] and no_draft))))
            if role != "greedy" and not item["timing_diagnostic"]:
                rounds = list(zip(item["rounds"], base["rounds"]))
                speed = item["speedup"] = dict(
                    decode=item["decode_tps"] / base["decode_tps"],
                    total=base["mean_total_ms"] / item["mean_total_ms"],
                    decode_by_round=[a["decode_tps"] / b["decode_tps"] for a, b in rounds],
                    total_by_round=[b["mean_total_ms"] / a["mean_total_ms"] for a, b in rounds])
                ratio = f" · к Original по ток/с {speed['decode']:.2f}× · по полному времени {speed['total']:.2f}×"
            label = display_mode(role) if role == "greedy" or group in ("text", "code") else f"{role} (Wide80)"
            print(f"{m4.GROUPS[group]} · {label} · {item['decode_tps']:.2f} ток/с"
                  f" · в среднем {item['mean_total_ms']:.1f} мс"
                  f" · ID и остановка {item['match_greedy']}/{item['requests']}{ratio}")
            if item["differences"]:
                print("Первое расхождение", item["differences"][0])
    return int(mismatch or not verified)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    for key in ("engine", "model", "draft", "lab", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--variant", choices=("original", "heretic"), help="verify the expected target weights")
    parser.add_argument("--action", choices=("map", "check", "lab"), default="check")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--draft-width", type=int, choices=(0, 8, 15), default=8,
                        help="Ширина дерева, 0 для адаптивного выбора")
    parser.add_argument("--linear", action="store_true", help="Добавить линейный DFlash2 на 8 позиций и Wide80")
    parser.add_argument("--linear4", action="store_true", help="Добавить линейный DFlash2 на 4 позиции и Wide80")
    parser.add_argument("--diagnostic", action="store_true", help="Только диагностика, например при эмуляции x86-64")
    parser.set_defaults(context=4096, ubatch=512)
    args = parser.parse_args(argv)
    args.vnni = os.environ.get("VOLNA_CPU_VNNI", "0")
    args.head4 = os.environ.get("VOLNA_CPU_HEAD4", "0")
    args.shortlist = bool(os.environ.get("VOLNA_DRAFT_IDS"))
    if args.vnni not in ("0", "1", "check"):
        parser.error("VOLNA_CPU_VNNI должен быть равен 0, 1 или check")
    if args.head4 not in ("0", "1", "check"):
        parser.error("VOLNA_CPU_HEAD4 допускает 0, 1 или check")
    if args.backend != "cpu" and (args.vnni != "0" or args.head4 != "0" or args.shortlist):
        parser.error("Для head4 и сокращённого словаря требуется CPU")
    if args.threads < 1:
        parser.error("Число потоков должно быть положительным")
    cases = m4.load(args.lab, "prompts.json")
    orders = m4.schedule(m4.load(args.lab, "plan.json"), cases)
    roles = ["greedy", "tree"]
    if args.linear or args.action == "map":
        roles.append("linear")
    if args.linear4:
        roles.append("linear4")
    if args.action == "map":
        orders = [["map"]]
    elif args.action == "check":
        orders = [[key for key in orders[0] if m4.request_mode(cases[key]) != "tools"] + ["ru_09"]]
    digest = weight_labels.fingerprint(args.model)
    variant = weight_labels.identify("text", digest, args.variant)
    print(f"LFM3-1.7B · {weight_labels.LABELS[variant]}")
    cpu = cpu_info(args.threads)
    print(f"{cpu['system']} {cpu['machine']} · {cpu['model'] or 'CPU'} · потоков {args.threads}"
          f" · доступных CPU {len(cpu['affinity']) if cpu['affinity'] else 'неизвестно'}"
          f" · ширина дерева {args.draft_width or 'адаптивная'}")
    print("Доступные ISA ·", " ".join(cpu["isa"]) or "неизвестно")
    print("Режим проверяется по журналам движка. Нативность запуска не установлена.")
    report = dict(status="incomplete", variant=variant, sha256={"model": digest},
                  backend=args.backend, host=f"{cpu['system']} {cpu['machine']}", cpu=cpu,
                  vnni=args.vnni, head4=args.head4, shortlist=args.shortlist, diagnostic=args.diagnostic, native_verified=False,
                  action=args.action, draft_width=args.draft_width, roles=roles, warmup_tokens=0 if args.action == "map" else 24,
                  context=args.context, threads=args.threads, ubatch=args.ubatch, runs=[], revision=m4.REVISION,
                  mode_verified=False, timing_diagnostic=True)
    with args.output.open("x", encoding="utf-8") as out:
        try:
            for rep, order in enumerate(orders):
                # Rotate optional roles too, then reverse each pair of rounds.
                shift = len(roles)//2 if rep >= 2 and len(roles) > 2 else 0
                sequence = roles[shift:] + roles[:shift]
                for role in (sequence if rep % 2 == 0 else reversed(sequence)):
                    report["runs"].append(run(args, cases, role, rep, order))
            return summarize(report)
        finally:
            json.dump(report, out, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    sys.exit(main())
