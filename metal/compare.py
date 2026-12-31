"""Compare two paths in one local LFM3 build. Exit 0 for a win, 2 for no win, 1 for errors."""
import argparse
from contextlib import closing, contextmanager
import hashlib
import http.client
import json
import math
import os
import platform
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time


EOS = 124900
MARKER = b"VOLNA_METAL active"
MIN_RATIO = 1.03
OPTIONS = dict(temperature=0, seed=187, repeat_penalty=1, stream=False,
               return_tokens=True, cache_prompt=False)


def template(text, tool=None):
    prefix = "<|startoftext|>"
    if tool:
        schema = json.dumps(tool, ensure_ascii=False)
        prefix += f"<|im_start|>system\n<tools>\n{schema}\n</tools><|im_end|>\n"
    return prefix + f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>"


CASES = {
    "warmup": (template("Перечисли цвета радуги и объясни, как появляется радуга."), 24),
    "text": (template("Как по тени дерева примерно определить стороны света в полдень? "
                      "Объясни начинающему туристу и расскажи об ограничениях метода."), 128),
    "code": (template("Напиши на Python функцию для проверки вложенных круглых, квадратных "
                      "и фигурных скобок. Объясни сложность и приведи три теста."), 128),
    "calls": (template(
        "Запроси показания всех датчиков по очереди. Теплица H41 датчик R15, "
        "теплица H32 датчик T72, теплица H26 датчик R37, теплица H17 датчик T84. "
        "Вызови функцию отдельно для каждой пары, без пояснений.",
        {"name": "read_sensor", "description": "Получить текущее показание датчика в теплице.",
         "parameters": {"type": "object", "properties": {
             "greenhouse": {"type": "string"}, "sensor": {"type": "string"}},
             "required": ["greenhouse", "sensor"], "additionalProperties": False}}), 256),
}
TASKS = tuple(name for name in CASES if name != "warmup")


def machine():
    return dict(chip=os.getenv("VOLNA_CHIP"), memory_gib=os.getenv("VOLNA_RAM"),
                os=platform.system(), macos=platform.mac_ver()[0], arch=platform.machine())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Local(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(path, endpoint, data=None):
    with closing(Local(path, 2 if data is None else 180)) as conn:
        conn.request("GET" if data is None else "POST", endpoint,
                     None if data is None else json.dumps(data).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 503 and endpoint == "/health":
            return {}
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} при обращении к {endpoint}")
        return json.loads(response.read())


def startup_tail(log, args):
    text = log.read_text(encoding="utf-8", errors="replace")
    for path in (args.server, args.model, args.draft, log.parent, Path.home()):
        if path:
            text = text.replace(str(path), "<path>")
    text = re.sub(r"/(?:Users|home|Volumes)/[^/\n]+", "<path>", text)
    return "\n".join(text.splitlines()[-12:])[-2000:]


@contextmanager
def server(args, mode):
    # A short, private socket path also fits the macOS sockaddr_un limit.
    with tempfile.TemporaryDirectory(prefix="volna-", dir="/tmp") as tmp:
        path = tmp + "/ab.sock"
        log = Path(tmp) / "stderr"
        cmd = [str(args.server), "-m", str(args.model), "--alias", "volna", "--host", path,
               "--no-webui", "--no-agent", "--no-slots", "--offline", "--jinja", "--reasoning", "off",
               "--parallel", "1", "--cache-ram", "0", "--no-cache-idle-slots", "--no-cache-prompt",
               "--no-context-shift", "--no-warmup", "-ngl", "99", "-fa", "on", "-b", "512",
               "-c", str(args.context), "-t", str(args.threads), "-ub", str(args.ubatch)]
        if args.eco:
            cmd += ["--poll", "0", "--poll-batch", "0"]
        if args.draft:
            cmd += ["-md", str(args.draft), "--spec-type", "draft-dflash2",
                    "--spec-draft-n-max", "15", "--spec-draft-ngl", "99"]
        env = dict(HOME=tmp, TMPDIR=tmp, PATH="/usr/bin:/bin:/usr/sbin:/sbin",
                   VOLNA_METAL="on" if mode == "custom" else "off")
        with log.open("wb") as err:
            proc = subprocess.Popen(cmd, cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=err)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    print(startup_tail(log, args), file=sys.stderr)
                    raise RuntimeError(f"llama-server завершился при запуске, код {proc.returncode}")
                try:
                    if request(path, "/health").get("status") == "ok":
                        break
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(0.1)
            else:
                print(startup_tail(log, args), file=sys.stderr)
                raise RuntimeError("Истекло время запуска llama-server")
            yield path, log
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def valid_ids(ids):
    return isinstance(ids, list) and bool(ids) and all(type(i) is int and i >= 0 for i in ids)


def generate(path, tokens, limit, draft):
    body = dict(OPTIONS, prompt=tokens, n_predict=limit)
    start = time.perf_counter_ns()
    response = request(path, "/completion", body)
    wall = (time.perf_counter_ns() - start) / 1e6
    ids, stats, stop = response["tokens"], response["timings"], response["stop_type"]
    if not valid_ids(ids) or not 1 < len(ids) <= limit or len(ids) != stats["predicted_n"]:
        raise ValueError("Некорректная последовательность выходных токенов")
    if (EOS in ids[:-1] or (stop, ids[-1] == EOS) not in (("eos", True), ("limit", False))
            or (stop == "limit" and len(ids) != limit) or response.get("truncated")):
        raise ValueError("Ответ не завершился на EOS или заданном лимите")
    if stats["cache_n"] != 0 or stats["prompt_n"] != len(tokens):
        raise ValueError("Обнаружено повторное использование или изменение запроса")
    prompt, decode = stats["prompt_ms"], stats["predicted_ms"]
    if not all(math.isfinite(v) and v > 0 for v in (prompt, decode, wall)):
        raise ValueError("Некорректное время генерации")
    drafted, accepted = stats.get("draft_n", 0), stats.get("draft_n_accepted", 0)
    if (drafted > 0) != draft or not 0 <= accepted <= drafted:
        raise ValueError("Счётчики DFlash2 не соответствуют режиму")
    return dict(ids=ids, stop=stop, wall_ms=wall, prompt_ms=prompt, decode_ms=decode,
                decode_tps=1000 * (len(ids) - 1) / decode, drafted=drafted, accepted=accepted)


def run(args, report):
    report["hashes"] = {k: digest(p) for k, p in
                        (("server", args.server), ("model", args.model), ("draft", args.draft)) if p}
    report["inputs"] = {}
    report["runs"] = []
    expected = {}
    for rep in range(args.repeats):
        modes = ("stock", "custom") if rep % 2 == 0 else ("custom", "stock")
        order = TASKS if rep % 2 == 0 else TASKS[::-1]
        for mode in modes:
            print(f"Раунд {rep + 1}/{args.repeats} · {mode}", flush=True)
            block = dict(mode=mode, round=rep + 1, rows={})
            report["runs"].append(block)
            with server(args, mode) as (path, log):
                for name in ("warmup", *order):
                    text, cap = CASES[name]
                    tokens = request(path, "/tokenize", dict(content=text, add_special=False,
                                                             parse_special=True))["tokens"]
                    if not valid_ids(tokens) or len(tokens) + cap > args.context:
                        raise ValueError(f"{name} · некорректный ввод или недостаточный контекст")
                    case = dict(prompt=text, tokens=tokens, limit=cap)
                    if report["inputs"].setdefault(name, case) != case:
                        raise ValueError(f"{name} · разные входные токены")
                    row = generate(path, tokens, cap, bool(args.draft))
                    block["rows"][name] = row
                # Each pipeline logs once per process, possibly during the warmup.
                stderr = log.read_bytes()
                active = MARKER in stderr
                block["metal_active"] = active
                block["kernels"] = [name for name in ("single", "tile")
                                    if re.search(MARKER + b" " + name.encode() + rb"(?=\s|$)", stderr)]
                required = "tile" if args.draft else "single"
                if mode == "stock" and active:
                    raise ValueError("stock · обнаружен маркер VOLNA_METAL active")
                if mode == "custom" and required not in block["kernels"]:
                    raise ValueError(f"custom · отсутствует маркер VOLNA_METAL active {required}")
            for name, row in block["rows"].items():
                if expected.setdefault(name, row["ids"]) != row["ids"]:
                    raise ValueError(f"{name} · расхождение выходных токенов, раунд {rep + 1}, {mode}")


def metrics(rows):
    tokens = sum(len(row["ids"]) for row in rows)
    decode = sum(row["decode_ms"] for row in rows)
    return dict(requests=len(rows), tokens=tokens, decode_ms=decode,
                decode_tps=1000 * (tokens - len(rows)) / decode,
                engine_ms=decode + sum(row["prompt_ms"] for row in rows),
                wall_ms=sum(row["wall_ms"] for row in rows))


def summarize(runs):
    result = {}
    for task in (*TASKS, "all"):
        item = {}
        for mode in ("stock", "custom"):
            item[mode] = metrics([run["rows"][k] for run in runs if run["mode"] == mode
                                  for k in TASKS if task == "all" or k == task])
        item["decode_ratio"] = item["custom"]["decode_tps"] / item["stock"]["decode_tps"]
        item["wall_ratio"] = item["custom"]["wall_ms"] / item["stock"]["wall_ms"]
        result[task] = item
    return result


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse(argv):
    parser = Parser(description="Сравнить стандартные и собственные ядра одной сборки llama-server.")
    parser.add_argument("--eco", action="store_true", help="Отключить активное ожидание на CPU")
    for name in ("server", "model", "draft", "output"):
        parser.add_argument("--" + name, type=Path, required=name != "draft")
    for name, default in (("context", 4096), ("threads", 4), ("ubatch", 128), ("repeats", 2)):
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args(argv)
    if args.repeats < 2 or args.repeats % 2:
        raise ValueError("--repeats должен быть положительным чётным числом")
    if args.context <= 0 or args.threads <= 0 or not 1 <= args.ubatch <= 512:
        raise ValueError("Проверьте размер контекста, количество потоков и размер блока (1–512)")
    args.server = args.server.resolve(strict=True)
    args.model = args.model.resolve(strict=True)
    if args.draft:
        args.draft = args.draft.resolve(strict=True)
    return args


def main(argv=None):
    try:
        args = parse(argv)
        report = dict(machine=machine(), options=OPTIONS, context=args.context, threads=args.threads, ubatch=args.ubatch,
                      repeats=args.repeats, eco=args.eco, min_decode_ratio=MIN_RATIO, status="error")
        fd = os.open(args.output, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            try:
                run(args, report)
                summary = summarize(report["runs"])
                total = summary["all"]
                win = total["decode_ratio"] >= MIN_RATIO and total["wall_ratio"] <= 1
                report.update(summary=summary, status="faster" if win else "no_gain")
            except (Exception, KeyboardInterrupt) as error:
                report["error"] = str(error) or "Измерение прервано"
                raise
            finally:
                json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
                out.write("\n")
        for task, item in summary.items():
            print(f"{task:>6}   {item['stock']['decode_tps']:.2f} → {item['custom']['decode_tps']:.2f} "
                  f"ток/с   {item['decode_ratio']:.3f}×   время {item['wall_ratio']:.3f}×")
        print("Ускорение подтверждено." if win else "Ускорение не подтверждено.")
        return 0 if win else 2
    except (Exception, KeyboardInterrupt) as error:
        print(f"Сравнение остановлено. {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
