"""Локальные экспериментальные варианты LFM3 для Apple Silicon."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryFile

if __package__:
    from . import app, gpu, m4, media_query, draft_profile, writing
else:
    import app, gpu, m4, media_query, draft_profile, writing

ROOT = Path(__file__).resolve().parents[1] / "models" / "heretic"
CACHE = Path.home() / "Library/Application Support/Volna"
ORIGINAL = {
    "text": "LFM3-1.7B-QAD-Q4_0.gguf",
    "vl": "LFM3-VL-2B-QAD-Q4_0.gguf",
    "omni": "LFM3-Omni-2B-Q4_0.gguf",
}
MODELS = {
    "text": ("LFM3-1.7B-DFlash2-Q4_0.gguf", None),
    "vl": ("LFM3-VL-2B-DFlash2-Q4_0.gguf", "mmproj-LFM3-VL-2B-F16.gguf"),
    "omni": ("LFM3-Omni-2B-DSpark-lite32K-Paretrix-Balanced.gguf", "mmproj-LFM3-Omni-2B-F16.gguf"),
}


def question(args, text):
    return writing.render(args.family,text,args.writing,media=bool(args.mmproj))


def parse_args(argv):
    parser = ArgumentParser(prog="bash Heretic.command", description=__doc__, allow_abbrev=False)
    parser.add_argument("family", choices=MODELS)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--ask", metavar="ВОПРОС", help="один вопрос")
    action.add_argument("--chat", action="store_true", help="вопросы без истории, выход по /exit")
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--greedy", action="store_true", help="генерировать без черновика")
    parser.add_argument("--core", action="store_true",
                        help="ускоренный одиночный проход Metal для текста, отдельно или вместе с --draft spark либо spark-ru")
    modes.add_argument("--draft", dest="draft_policy", default="auto",
                       choices=("auto","stock","adapted","previous","fusion","spark","spark-ru","spark-next","compact","native","native-stock","matrix","fast","stride","flow","flow3"),
                       help="auto выбирает установленный профиль, previous запускает предыдущую Volna, "
                            "fusion включает объединённые ядра и адаптивное дерево, "
                            "spark переключает DSpark по покрытию словаря Omni, "
                            "spark и fusion без файлов проверяют спорные токены текста Omni, "
                            "spark-ru использует повторы для русского текста Omni без медиафайлов, "
                            "spark-next сочетает Core, поиск похожих фраз и раннее отключение слабого черновика Omni, "
                            "compact дополнительно сокращает словарь черновика у 1.7B. "
                            "Для Heretic text доступны native с дообученным черновиком "
                            "и native-stock с исходным DFlash2 на том же движке Metal. "
                            "Режим matrix использует новые матричные ядра и исходный DFlash2. "
                            "Режим fast добавляет пакетную перепроверку спорных токенов. "
                            "Экспериментальный flow3 включает парные ядра Metal, поиск повторов на ветвях и ранний старт DFlash2. "
                            "В flow расчёт кэша DFlash2 начинается до завершения проверки LFM3. "
                            "Экспериментальный stride меняет приоритет ветвей и учитывает короткие повторы.")
    parser.add_argument("--original", action="store_true",
                        help="использовать исходные веса Liquid AI для сравнения")
    parser.add_argument("--writing", choices=writing.MODES, default="auto",
                        help="режим художественного письма для 1.7B и VL, по умолчанию auto")
    parser.add_argument("--cap", type=int, default=256, help="лимит ответа от 1 до 1024 токенов, по умолчанию 256")
    parser.add_argument("files", nargs="*", type=Path, metavar="ФАЙЛ",
                        help="от 1 до 4 изображений для VL или Omni, аудио только для Omni")
    parser.set_defaults(context=4096, threads=4, ubatch=512, tree_cost_ratio=1.34)
    args = parser.parse_intermixed_args(argv)
    if not 1 <= args.cap <= 1024:
        parser.error("Укажите --cap от 1 до 1024.")
    draft, projection = MODELS[args.family]
    args.engine = ROOT / "volna-wide"
    args.model = ROOT / (args.family + ".gguf")
    if args.original:
        args.model = CACHE / ORIGINAL[args.family]
    if args.core and (args.greedy or args.files or args.draft_policy not in ("auto","spark","spark-ru")):
        parser.error("Для --core выберите текст без файлов и без --greedy. Совместимые черновики — spark и spark-ru.")
    args.tree = not args.greedy and (not args.core or args.draft_policy in ("spark","spark-ru"))
    args.role = "tree8" if args.tree else "greedy"
    args.draft = CACHE / draft if args.tree else None
    args.mmproj = CACHE / projection if projection else None
    # The Omni DSpark draft has its own vocabulary.
    args.vocab = ROOT / "freq.ids" if args.tree and args.family != "omni" else None
    folder=ROOT/"drafts"
    settings=folder/"settings.json"
    args.tuning={}
    text_omni = args.family == "omni" and not args.files and args.draft_policy in ("spark","fusion")
    if args.core and not args.tree:
        args.engine = ROOT / "core" / "volna-wide"
    if text_omni or args.core or (args.greedy and not args.files):
        args.mmproj = None
    if args.draft_policy == "compact" and args.family != "text":
        parser.error("Профиль compact проверялся только для text.")
    args.native = args.draft_policy in ("native", "native-stock", "matrix", "fast", "stride", "flow", "flow3")
    if args.native and (args.family != "text" or args.original):
        parser.error(f"Профиль {args.draft_policy} доступен только для Heretic text без --original.")
    if args.draft_policy == "spark" and (args.family != "omni" or (args.original and args.files)):
        parser.error("Профиль spark доступен для текста Omni и для медиа Heretic Omni.")
    if args.draft_policy in ("spark-ru","spark-next"):
        if args.family != "omni" or args.files:
            parser.error(f"Профиль {args.draft_policy} предназначен для текста Omni без файлов.")
        args.mmproj = None
    args.adaptive = args.tree and args.draft_policy in ("fusion","compact","spark","spark-ru","spark-next")
    selection = ROOT/"fusion"/"settings.json"
    if args.tree and args.draft_policy == "auto" and selection.is_file() and (selection.parent/"volna-wide").is_file():
        try:
            enabled = json.loads(selection.read_bytes())["original" if args.original else "heretic"]
            if not isinstance(enabled, list) or not all(f in MODELS for f in enabled):
                raise ValueError("Неверный список моделей.")
            args.adaptive = args.family in enabled
        except (KeyError,TypeError,OSError,ValueError) as e:
            parser.error(f"Не удалось открыть настройки fusion — {e}")
    use_spark = args.draft_policy == "spark" or (
        args.draft_policy == "auto" and args.adaptive and args.family == "omni" and not args.original
        and (ROOT/"spark"/"enabled").is_file() and (ROOT/"spark"/"volna-wide").is_file())
    if args.native or args.adaptive:
        if text_omni:
            config = draft_profile.omni_text_profile(ROOT, args.draft_policy)
        elif args.draft_policy in ("spark-ru","spark-next"):
            config = draft_profile.spark_profile(ROOT)
            # The original spark-ru binary predates Core. The newer binary
            # also runs the copy-only control with VOLNA_OMNI_NEXT unset.
            config["engine"] = ROOT/("spark-next" if args.core else args.draft_policy)/"volna-wide"
            config["draft"] = CACHE/draft
            config["env"].update(VOLNA_SPARK_COPY="2", VOLNA_CLOSE="1", VOLNA_RECHECK="1")
            if args.draft_policy == "spark-next":
                config["env"].update(dict.fromkeys(draft_profile.CORE_FLAGS,"1"))
                config["env"]["VOLNA_OMNI_NEXT"] = "1"
        elif use_spark:
            config = draft_profile.spark_profile(ROOT)
        elif args.draft_policy == "flow3":
            config = draft_profile.flow3_profile(ROOT)
        elif args.draft_policy == "flow":
            config = draft_profile.flow_profile(ROOT)
        elif args.draft_policy == "stride":
            config = draft_profile.stride_profile(ROOT)
        elif args.draft_policy == "fast":
            config = draft_profile.fast_profile(ROOT)
        elif args.draft_policy == "matrix":
            config = draft_profile.matrix_profile(ROOT)
        elif args.native:
            config = draft_profile.native_profile(ROOT, stock=args.draft_policy == "native-stock")
        elif args.draft_policy == "compact":
            config = draft_profile.compact_profile(ROOT)
        else:
            config = draft_profile.fusion_profile(ROOT, args.family, original=args.original)
        args.engine = config["engine"]
        args.draft = config.get("draft", args.draft)
        args.vocab = config.get("vocab", args.vocab)
        args.tuning = config["env"]
        args.adaptive = args.tuning.get("VOLNA_ADAPT") == "1"
    elif args.tree and args.draft_policy!="stock" and (settings.is_file() or args.draft_policy=="adapted"):
        try:
            params=json.loads(settings.read_text())[args.family]
            if args.draft_policy=="adapted" or params.get("enabled") is True:
                custom=draft_profile.profile(folder,args.family,params,
                                             original_draft=args.draft if args.original else None)
                args.draft=Path(custom["draft"])
                args.engine=folder/"volna-wide"
                args.tuning=custom["env"]
                if "VOLNA_DRAFT_IDS" in args.tuning:
                    args.vocab=Path(args.tuning["VOLNA_DRAFT_IDS"])
        except (AttributeError,KeyError,TypeError,OSError,ValueError) as e:
            parser.error(f"Не удалось открыть настройку черновика — {e}")
    if args.core:
        args.tuning.update(dict.fromkeys(draft_profile.CORE_FLAGS, "1"))
    if args.mmproj and not 1 <= len(args.files) <= 4:
        parser.error("Для VL и Omni нужны от 1 до 4 файлов.")
    if not args.mmproj and args.files:
        parser.error("Для файлов выберите vl или omni.")
    if not args.chat:
        args.prompt = question(args, args.ask)
    for path in args.files:
        if not path.is_file():
            parser.error(f"Не найден файл — {path}")
    args.media = [str(path.resolve()) for path in args.files]
    args.audios = sum(map(media_query.is_audio, args.files))
    if args.audios and args.family != "omni":
        parser.error("Для аудио выберите omni.")
    for path in (args.engine, args.model, args.mmproj, args.draft, args.vocab):
        if path and not path.is_file():
            parser.error(f"Не найден локальный файл — {path}")
    if not os.access(args.engine, os.X_OK):
        parser.error(f"Нет права на запуск — {args.engine}")
    args.vocab_limit=int(args.tuning.get("VOLNA_DRAFT_LIMIT",48000))
    args.spark_guard = "VOLNA_SPARK_GUARD" in args.tuning
    args.spark_mix = int(args.tuning.get("VOLNA_SPARK_MIX", "0"))
    args.spark_copy = int(args.tuning.get("VOLNA_SPARK_COPY", "0"))
    if args.vocab and args.vocab.stat().st_size != args.vocab_limit * 4:
        parser.error("Неверный размер словаря черновика.")
    return args


def verify_text(args, row, log, kernels):
    tree = m4.block_stats([dict(row, id="ask", role=args.role)], True).get("tree")
    if (row["tree"] is not args.tree or row["mode"] != "text" or row["draft_width"] != (8 if args.tree else 0)
            or row.get("spark_copy",0) != args.spark_copy
            or (tree and tree["invalid_passes"])
            or ((tree or args.spark_copy) and not m4.tree_passes_match(
                dict(row, cap=args.cap), 8, adaptive=args.adaptive, guard=args.spark_guard,
                spark_mix=args.spark_mix, spark_copy=args.spark_copy,
                omni_next=args.draft_policy == "spark-next"))):
        raise RuntimeError("Не подтверждён запрошенный режим ответа.")
    if tree:
        kernels.update(f"tree{w}" for w in tree["widths"])
    fd = log.fileno()
    info = gpu.inspect_log(os.pread(fd, os.fstat(fd).st_size, 0))
    if (not info["gpu_verified"] or not info["metal_log"] or info["dflash"] != args.tree
            or (args.tree and info["feature_transport"] != "device") or set(info["kernels"]) != kernels):
        raise RuntimeError("Журнал не подтверждает работу Metal.")


def check_kernels(args, row, kernels, log):
    if args.tuning.get("VOLNA_CORE_FFN") and any(p["width"] == 1 for p in row["passes"]):
        lines = set(os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0).splitlines())
        expected = {b"VOLNA_CORE_FFN active", b"VOLNA_SOLO active"}
        # A new shape must first build the graph, then record commands. Only
        # long uninterrupted runs without a draft require replay as evidence.
        if not args.tree and len(row["passes"]) >= 8:
            expected.add(b"VOLNA_CORE_STREAM active")
        if not expected.issubset(lines):
            raise RuntimeError("Не подтверждён одиночный проход Metal.")
    if args.adaptive and args.tuning.get("VOLNA_RECHECK") and args.draft_policy in ("spark","fusion"):
        lines = set(os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0).splitlines())
        expected = {b"VOLNA_RECHECK active width=16", b"VOLNA_CLOSE active"}
        if row.get("close",{}).get("batches",0):
            expected.add(b"VOLNA_RECHECK vectors")
        if "batches" not in row.get("close",{}) or not expected.issubset(lines):
            raise RuntimeError("Не подтверждена перепроверка текста Omni.")
    if args.tuning.get("VOLNA_SPARK_COPY") and args.draft_policy in ("spark-ru","spark-next"):
        raw = set(os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0).splitlines())
        expected = {b"VOLNA_SPARK_COPY active 2", b"VOLNA_RECHECK active width=16",
                    b"VOLNA_CLOSE active", b"VOLNA_SPARK_MIX active 2"}
        if args.draft_policy == "spark-next":
            expected.add(b"VOLNA_OMNI_NEXT active 1")
        if row.get("close",{}).get("batches",0)>0:
            expected.add(b"VOLNA_RECHECK vectors")
        if "batches" not in row.get("close",{}) or not expected.issubset(raw):
            raise RuntimeError("Не подтверждена перепроверка " + args.draft_policy)
    if "tree8" not in kernels or not (args.adaptive or args.native):
        return
    flags = ("VOLNA_FUSE", "VOLNA_CONV_FUSE", "VOLNA_SHARED", "VOLNA_DRAFT_FUSE", "VOLNA_SELECTOR")
    if args.native:
        # A fresh shape first builds, then records, then replays the graph.
        # Look at consecutive passes of this answer, not a previous chat turn.
        consecutive = 0
        for p in row["passes"]:
            consecutive = consecutive + 1 if p["source"] == "tree" and p["width"] == 8 else 0
            if consecutive >= 4:
                break
        else:
            return
        flags += draft_profile.NATIVE_FLAGS + draft_profile.MATRIX_FLAGS + draft_profile.FAST_FLAGS
    raw = os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0)
    missing = [key for key in flags if key in args.tuning and (key + " active").encode() not in raw]
    if args.tuning.get("VOLNA_SPARK_MIX"):
        if ("VOLNA_SPARK_MIX active "+args.tuning["VOLNA_SPARK_MIX"]).encode() not in raw.splitlines():
            missing.append("VOLNA_SPARK_MIX")
        if args.tuning.get("VOLNA_BATCH") == "1" and b"VOLNA_BATCH ready" not in raw.splitlines():
            missing.append("VOLNA_BATCH")
        for name in ("VOLNA_ORDERED", "VOLNA_NATIVE_HEAD", "VOLNA_DOWN", "VOLNA_STRIPE"):
            if (name + " active").encode() not in raw:
                missing.append(name)
        if any(p["source"] == "greedy" for p in row["passes"]) and b"VOLNA_SOLO active" not in raw:
            missing.append("VOLNA_SOLO")
    if args.draft_policy in ("matrix", "fast", "stride", "flow", "flow3"):
        for name in ("VOLNA_DOWN active down", "VOLNA_DOWN active projection",
                     "VOLNA_STREAM active draft", "VOLNA_STREAM active target"):
            if name.encode() not in raw:
                missing.append(name)
        if args.draft_policy in ("fast", "stride", "flow", "flow3") and row.get("close",{}).get("batches",0)>0:
            if b"VOLNA_RECHECK vectors" not in raw:
                missing.append("VOLNA_RECHECK vectors")
        if args.draft_policy in ("flow","flow3"):
            for flag in ("VOLNA_PIPE", "VOLNA_BODY", "VOLNA_WINDOW"):
                if (flag+" active "+args.tuning[flag]).encode() not in raw.splitlines():
                    missing.append(flag)
            if args.tuning["VOLNA_PIPE"] == "3" and b"VOLNA_PARALLEL active" not in raw.splitlines():
                missing.append("VOLNA_PARALLEL")
            if args.draft_policy == "flow3":
                if b"VOLNA_PASS3 active" not in raw.splitlines():
                    missing.append("VOLNA_PASS3")
                # Short replies may finish before a draft can be reused.
                if "overlap" not in row or (row["overlap"]["reused"] and b"VOLNA_OVERLAP active" not in raw.splitlines()):
                    missing.append("VOLNA_OVERLAP")
        if args.draft_policy == "stride":
            if b"VOLNA_BRANCH active mode=1" not in raw.splitlines():
                missing.append("VOLNA_BRANCH")
            if row.get("hybrid", {}).get("nodes", 0) and b"VOLNA_HYBRID active" not in raw.splitlines():
                missing.append("VOLNA_HYBRID")
    if missing:
        raise RuntimeError("Не подтверждён запуск ядер Metal — " + ", ".join(missing))


def run(args):
    selected = ("adapted" if args.draft.parent == ROOT/"drafts" else "stock") if args.tree else "off"
    label = "Liquid AI" if args.original else "Heretic"
    route = "tree8 + greedy" if args.spark_guard else args.role
    if args.core:
        route = f"{args.draft_policy} · DSpark + core" if args.tree else "core · greedy"
    elif args.native:
        selected = "trained" if args.draft_policy == "native" else "stock"
        route = "native · tree8/15 + greedy" if args.adaptive else "native · tree8"
        if args.draft_policy in ("matrix","fast","stride","flow","flow3"):
            route = args.draft_policy+" · tree8"
    elif args.draft_policy == "spark-next":
        route = "spark-next · DSpark + Core + поиск похожих фраз"
    elif args.spark_copy:
        route = "spark-ru · DSpark + проверка повторов"
    elif args.tuning.get("VOLNA_SPARK_MIX"):
        route = "spark · DSpark + greedy"
    elif args.adaptive:
        route = "fusion · tree8/15 + greedy"
        if args.draft_policy == "compact":
            route += " · compact"
    print(f"LFM3 {label} · {args.model.name} · {route} · draft {selected} · writing {args.writing}", file=sys.stderr)
    for key in ("VOLNA_OMNI_NEXT","VOLNA_FLOW8","VOLNA_FLOW8_ALT","VOLNA_RECHECK_LEAN","VOLNA_RECHECK_STRIP",
                "VOLNA_SPARK_COPY","VOLNA_DRAFT_IDS","VOLNA_DRAFT_DEPTH","VOLNA_SHAPE_TEMP","VOLNA_SHAPE_FAST",
                "VOLNA_SHAPE_DECAY","VOLNA_TOP16","VOLNA_DRAFT_LIMIT","VOLNA_SPARK_COMPACT",
                "VOLNA_DRAFT_Q4","VOLNA_SPARK_GUARD","VOLNA_FUSE","VOLNA_CONV_FUSE","VOLNA_SHARED",
                "VOLNA_ADAPT","VOLNA_ADAPT_COST","VOLNA_DRAFT_FUSE","VOLNA_SELECTOR",
                "VOLNA_PACK","VOLNA_GATE","VOLNA_RECHECK_AUDIT","VOLNA_REUSE","VOLNA_REUSE2",
                "VOLNA_JOIN","VOLNA_JOIN2","VOLNA_DUO","VOLNA_LOCALITY","VOLNA_HEAD2","VOLNA_SUBMIT",
                "VOLNA_BRANCH","VOLNA_HYBRID","VOLNA_LAYERS","VOLNA_TILE8","VOLNA_PANEL",
                "VOLNA_SPARK_MIX","VOLNA_SOLO","VOLNA_BATCH","VOLNA_SOLO_ATTN",
                "VOLNA_PIPE","VOLNA_BODY","VOLNA_WINDOW","VOLNA_PIPE_TRACE",
                *draft_profile.NATIVE_FLAGS, *draft_profile.MATRIX_FLAGS, *draft_profile.FAST_FLAGS,
                *draft_profile.CORE_FLAGS, *draft_profile.FLOW3_FLAGS):
        os.environ.pop(key,None)
    os.environ.update(args.tuning)
    if args.vocab:
        os.environ["VOLNA_DRAFT_IDS"] = str(args.vocab)
    kernels = set()
    with TemporaryFile() as log, app.worker(args, metal="off", log=log) as generate:
        if args.vocab:
            fd = log.fileno()
            info = gpu.inspect_log(os.pread(fd, os.fstat(fd).st_size, 0))
            if not args.vocab_limit <= (info["draft_vocab"] or 0) < 128000:
                raise RuntimeError(f"Движок не подтвердил применение {args.vocab.name}.")
        if "VOLNA_DRAFT_DEPTH" in args.tuning:
            raw=os.pread(log.fileno(),os.fstat(log.fileno()).st_size,0)
            if (("VOLNA_DRAFT_DEPTH "+args.tuning["VOLNA_DRAFT_DEPTH"]).encode() not in raw.splitlines()
                    or (args.family=="omni" and b"VOLNA_SPARK compact" not in raw.splitlines())
                    or (b"VOLNA_SPARK guard" in raw.splitlines()) != ("VOLNA_SPARK_GUARD" in args.tuning)):
                raise RuntimeError("Не подтверждён режим черновика.")
        if args.chat:
            print("Вопросы без истории. Для выхода введите /exit.", file=sys.stderr)
        while True:
            try:
                if args.chat:
                    if sys.stdin.isatty():
                        print("Вы › ", end="", file=sys.stderr, flush=True)
                    line = sys.stdin.readline()
                    if not line or line.strip() in ("/exit", "/quit"):
                        break
                    if not line.strip():
                        continue
                    prompt = question(args, line.strip())
                else:
                    prompt = args.prompt
                row = generate(prompt, 80 if args.tree else 1, args.cap, mode="text", tree=args.tree,
                               draft_width=8, tree_cost_ratio=args.tree_cost_ratio, media=args.media or None,
                               cache_media=bool(args.chat and args.media))
            except ValueError as error:
                if not args.chat:
                    raise
                print(error, file=sys.stderr)
                continue
            if (row.get("spark_guard",False) is not ("VOLNA_SPARK_GUARD" in args.tuning)
                    or row.get("adaptive_cost") != (float(args.tuning["VOLNA_ADAPT_COST"]) if args.adaptive else None)
                    or row["stop"] not in ("eos", "limit") or not 1 <= len(row["tokens"]) <= args.cap
                    or (row["stop"] == "limit" and len(row["tokens"]) != args.cap)):
                raise RuntimeError("Некорректная остановка генерации.")
            verify = media_query.verify if args.mmproj else verify_text
            verify(args, row, log, kernels)
            check_kernels(args, row, kernels, log)
            print(row["text"], flush=True)
            if not args.chat:
                break
    return 0


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
