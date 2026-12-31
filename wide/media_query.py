"""Задать локальной LFM3 вопрос об изображениях или аудиозаписях."""
from argparse import ArgumentParser
import math
import os
from pathlib import Path
import re
import sys
import tempfile

if __package__:
    from . import app, gpu, m4
    from .media_bench import WIDTHS
else:
    import app, gpu, m4
    from media_bench import WIDTHS


def question(text):
    text = text.strip()
    if not text or len(text.encode()) > 32768 or any(s in text for s in ("<|", "<__media__>", "\0")):
        raise ValueError("Нужен вопрос до 32 КБ без служебных маркеров.")
    return text


def is_audio(path):
    # Match mtmd-helper.cpp even if someone renamed a recording.
    with path.open("rb") as src:
        header = src.read(12)
    return (path.suffix.lower() in (".wav", ".flac", ".mp3") or header.startswith((b"fLaC", b"ID3"))
            or (header[:4] == b"RIFF" and header[8:] == b"WAVE")
            or (len(header) >= 2 and header[0] == 255 and header[1] & 224 == 224))


def parse_args(argv):
    parser = ArgumentParser(description=__doc__)
    for key in ("engine", "model", "mmproj", "draft"):
        parser.add_argument("--" + key, type=Path, required=key != "draft")
    parser.add_argument("--family", choices=("vl", "omni"), required=True)
    # app.worker reserves args.policy for a per-mode dictionary.
    parser.add_argument("--policy", dest="role", choices=WIDTHS, default="greedy",
                        type=lambda mode: "greedy" if mode == "original" else mode,
                        metavar="{original,tree8,tree15,adaptive}")
    parser.add_argument("--tree-cost-ratio", type=float, default=1.34)
    parser.add_argument("--cap", type=int, default=256)
    parser.add_argument("--direct", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ask")
    mode.add_argument("--chat", action="store_true")
    parser.add_argument("files", nargs="+", type=Path)
    parser.set_defaults(context=4096, threads=4, ubatch=512)
    args = parser.parse_args(argv)
    if not args.chat:
        args.ask = question(args.ask)
    args.tree = args.role != "greedy"
    if args.tree != bool(args.draft):
        parser.error("Для дерева нужен --draft. В режиме Original опустите --draft.")
    if not 1 <= args.cap <= 1024 or not 0 < args.tree_cost_ratio < math.inf:
        parser.error("Нужны лимит 1–1024 токена и конечная положительная стоимость дерева.")
    if len(args.files) > 4:
        parser.error("Можно передать от одного до четырёх файлов.")
    for path in (args.engine, args.model, args.mmproj, args.draft, *args.files):
        if path is not None and not path.is_file():
            parser.error(f"Файл не найден — {path}")
    args.engine = args.engine.resolve()
    args.audios = sum(map(is_audio, args.files))
    if args.audios and args.family != "omni":
        parser.error("Для аудио выберите модель Omni.")
    args.media = [str(path.resolve()) for path in args.files]
    return args


def verify(args, row, log, kernels):
    info = row.get("media") or {}
    if (info.get("gpu") is not True or info["images"] != len(args.media)-args.audios or info["audios"] != args.audios
            or not 0 < info["positions"] <= row["prompt_tokens"] - len(row["prompt_ids"])
            or not isinstance(info["cache_hit"], bool) or (info["cache_hit"] and not args.chat)):
        raise RuntimeError("Не удалось подтвердить обработку файлов на GPU.")
    blocks = m4.block_stats([dict(row, id="media", role=args.role)], True).get("tree")
    width = WIDTHS[args.role]
    if (row["mode"] != "text" or row["tree"] is not args.tree or row["stop"] not in ("limit", "eos")
            or (row["stop"] == "limit" and len(row["tokens"]) != args.cap)
            or (args.tree and (row["draft_width"] != width or row["tree_cost_ratio"] != args.tree_cost_ratio))
            or (blocks and (blocks["invalid_passes"] or not m4.tree_passes_match(
                dict(row, cap=args.cap), width, guard=getattr(args, "spark_guard", False),
                adaptive=getattr(args, "adaptive", False), spark_mix=getattr(args, "spark_mix", 0))))):
        raise RuntimeError("Не удалось подтвердить выбранный режим генерации.")
    if blocks:
        kernels.update(f"tree{w}" for w in blocks["widths"])
    kernels.update(f"tree{w}" for w in row.get("first_kernels", []))
    # The live child shares this file offset. A seek could overwrite its next log entries.
    log.flush()
    fd = log.fileno()
    stderr = os.pread(fd, os.fstat(fd).st_size, 0)
    device = gpu.inspect_log(stderr)
    if (not device["gpu_verified"] or not device["metal_log"] or device["dflash"] != args.tree
            or (args.tree and device["feature_transport"] != "device") or set(device["kernels"]) != kernels
            or re.findall(rb"^VOLNA_MEDIA ready (\S+)$", stderr, re.MULTILINE) != [args.family.encode()]
            or not re.search(rb"^mtmd_backends: using MTL\d+ backend$", stderr, re.MULTILINE)):
        raise RuntimeError("Журнал Metal не подтверждает выбранные модели и ядра GPU.")
    return blocks


def run(args):
    kernels = set()
    with tempfile.TemporaryFile() as log, app.worker(args, metal="off", log=log) as generate:
        if args.chat:
            print("Вопросы об одних и тех же файлах без истории диалога. Для выхода введите /exit.")
        while True:
            try:
                text = args.ask
                if args.chat:
                    text = input("Вы › " if sys.stdin.isatty() else "").strip()
                    if text in ("/exit", "/quit"):
                        break
                    if not text:
                        continue
                    text = question(text)
                row = generate(text, 80 if args.tree else 1, args.cap, tree=args.tree, mode="text",
                               media=args.media, cache_media=args.chat, draft_width=WIDTHS[args.role] if args.tree else 8,
                               tree_cost_ratio=args.tree_cost_ratio)
            except EOFError:
                break
            except ValueError as exc:
                if not args.chat:
                    raise
                print(exc, file=sys.stderr)
                continue
            try:
                blocks = verify(args, row, log, kernels)
            except (KeyError, TypeError, ZeroDivisionError) as exc:
                raise RuntimeError("Некорректный ответ движка медиа.") from exc
            count = len(row["tokens"])
            first, total = row["ttft_ms"], row["total_ms"]
            if not (1 <= count <= args.cap and 0 < first <= total < math.inf and (count == 1 or first < total)):
                raise RuntimeError("Некорректное число токенов или время ответа.")
            print(row["text"].strip() or "Модель завершила ответ без текста.")
            details = [f"{count} токенов", f"первый токен за {first:.0f} мс", f"всего {total:.0f} мс"]
            if count > 1:
                details.append(f"{1000*(count-1)/(total-first):.1f} ток/с")
            if blocks:
                details.append("проходы дерева " + ", ".join(f"{w} поз. × {n}" for w, n in blocks["widths"].items()))
            if row["media"]["cache_hit"]:
                details.append("медиа из кэша")
            if row.get("direct_retry"):
                details.append("повтор Direct")
            if row["stop"] == "limit":
                details.append("достигнут лимит")
            print(" · ".join(details), flush=True)
            if not args.chat:
                break
    return 0


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
