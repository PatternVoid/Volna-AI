"""Run LFM3 locally on Apple silicon. First use downloads public weights and builds Metal."""
from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macbench import measure, profiles, schema
from wide import app, heretic_chat, writing

CACHE = Path.home() / "Library/Application Support/Volna/macbench"


def options(argv):
    parser = ArgumentParser(prog="/bin/bash Volna.command", description=__doc__, allow_abbrev=False)
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--ask", metavar="TEXT", help="answer one prompt and exit")
    prompt.add_argument("--chat", action="store_true", help="independent prompts, one per line (default)")
    parser.add_argument("--family", "--model", choices=tuple(schema.MODELS), default="text",
                        help="text (default), vl or omni. All three use text input and output here.")
    parser.add_argument("--heretic", action="store_true",
                        help="use modified weights, created separately on first use")
    parser.add_argument("--mode", help="text and vl use flow (default), fast or original. "
                        "Omni uses spark (default), fusion or original.")
    parser.add_argument("--cap", type=int, default=256, help="maximum output tokens, 1–1024 (default 256)")
    parser.add_argument("--stats", action="store_true", help="print local timings on stderr")
    args = parser.parse_args(argv)
    if args.mode == "original":
        args.mode = "greedy"
    if args.mode is None:
        args.mode = "spark" if args.family == "omni" else "flow"
    if args.mode not in schema.modes(args.family):
        parser.error(f"{args.family} supports " + ", ".join(schema.MODE_LABELS[m].lower() for m in schema.modes(args.family)))
    if not 1 <= args.cap <= 1024:
        parser.error("--cap must be between 1 and 1024")
    if args.ask is not None:
        try:
            args.ask = writing.render(args.family, args.ask)
        except ValueError:
            parser.error("Use a nonempty prompt of up to 8192 characters without special chat markers.")
    return args


def install(args):
    # No benchmark or uploader is started. Only the local installer is shared.
    variant = "heretic" if args.heretic else "original"
    command = ["/bin/bash", ROOT/"macbench/install.sh", CACHE, args.family, variant]
    weights = profiles.weight_directory(args.family) if args.heretic else None
    if weights is not None:
        command.append(weights)
    subprocess.run(command, cwd=ROOT, check=True, stdout=sys.stderr, stdin=subprocess.DEVNULL)
    profiles.verify_links(CACHE, args.family, variant, weights)
    cfg = profiles.configure(CACHE, args.mode, args.family)
    cfg.model = cfg.model.resolve(strict=True)
    if cfg.draft:
        cfg.draft = cfg.draft.resolve(strict=True)
    cfg.cap = args.cap
    cfg.role = "tree8" if cfg.tree else "greedy"
    cfg.spark_copy = 0
    cfg.spark_guard = "VOLNA_SPARK_GUARD" in cfg.tuning
    return cfg


def session(args, cfg):
    label = "Heretic weights" if args.heretic else "Stock weights"
    print(f"Volna · {label} · {schema.MODELS[args.family]} · {schema.MODE_LABELS[args.mode]} · local text", file=sys.stderr)
    if args.ask is None:
        print("Each line starts a new conversation. Enter /exit to quit.", file=sys.stderr)
    kernels = set()
    with TemporaryFile() as log, measure.settings(cfg.tuning), app.worker(cfg, log=log) as generate:
        while True:
            try:
                prompt = args.ask
                if prompt is None:
                    if sys.stdin.isatty():
                        print("You › ", end="", file=sys.stderr, flush=True)
                    line = sys.stdin.readline()
                    if not line or line.strip() in ("/exit", "/quit"):
                        break
                    if not line.strip():
                        continue
                    prompt = writing.render(args.family, line)
                row = generate(prompt, 80 if cfg.tree else 1, cfg.cap, mode="text", tree=cfg.tree,
                               draft_width=8, tree_cost_ratio=1.34)
            except ValueError as exc:
                if args.ask is not None:
                    raise
                print(exc, file=sys.stderr)
                continue
            if row["stop"] not in ("limit", "eos") or not 1 <= len(row["tokens"]) <= cfg.cap:
                raise RuntimeError("Unexpected generation length or stop condition.")
            heretic_chat.verify_text(cfg, row, log, kernels)
            heretic_chat.check_kernels(cfg, row, kernels, log)
            print(row["text"], flush=True)
            if args.stats:
                print(f"{len(row['tokens'])} tokens · first token {row['ttft_ms']:.1f} ms · "
                      f"decode {row['decode_tps']:.1f} tok/s · {row['stop']}", file=sys.stderr)
            if args.ask is not None:
                break


def main(argv=None):
    args = options(argv)
    os.umask(0o077)
    try:
        CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
        # The installer changes two shared links when switching model families.
        with (CACHE/"benchmark.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another Volna chat or benchmark is using the model cache.")
            session(args, install(args))
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Volna stopped. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
