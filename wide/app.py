"""Single-origin local demo and repeatable Wide vs. greedy measurements."""
import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import threading
import time

if __package__:
    from .predict import predict
else:
    from predict import predict


def request_mode(data):
    mode = data.get("mode", "tools" if "tool" in data else "text")
    if mode not in ("text", "code", "tools"):
        raise ValueError("Укажите режим text, code или tools.")
    return mode


def parse_request(data):
    if not isinstance(data, dict):
        raise ValueError("Ожидается JSON-объект.")
    width = data.get("width", 80)
    compare = data.get("compare", False)
    if type(width) is not int or not 1 <= width <= 80 or type(compare) is not bool:
        raise ValueError("Укажите целую ширину от 1 до 80 и режим сравнения.")
    text, tool = data.get("text"), data.get("tool")
    if not isinstance(text, str) or not text.strip() or len(text) > 8192:
        raise ValueError("Введите запрос длиной до 8192 символов.")
    mode = request_mode(data)
    if mode != "tools":
        if "tool" in data or any(tag in text for tag in ("<|", "<tools>", "</tools>", "\x00")):
            raise ValueError("Для текста и кода уберите схему функции и служебные маркеры.")
        prompt = ("<|startoftext|><|im_start|>user\n" + text.strip() +
                  "<|im_end|>\n<|im_start|>assistant\n<think></think>")
        prompt.encode("utf-8")
        return prompt, width, compare
    if isinstance(tool, dict) and tool.get("type") == "function":
        tool = tool.get("function")
    if not (isinstance(tool, dict) and isinstance(tool.get("name"), str) and tool["name"].strip()
            and isinstance(tool.get("parameters"), dict)):
        raise ValueError("Нужна одна функция с именем name и схемой parameters.")
    schema = json.dumps(tool, ensure_ascii=False, allow_nan=False)
    if len(schema) > 8192 or any(tag in value for value in (text, schema)
                                 for tag in ("<|", "<tools>", "</tools>", "\x00")):
        raise ValueError("Проверьте длину схемы и уберите служебные маркеры из запроса.")
    prompt = ("<|startoftext|><|im_start|>system\n<tools>\n" + schema +
              "\n</tools><|im_end|>\n<|im_start|>user\n" + text.strip() +
              "<|im_end|>\n<|im_start|>assistant\n<think></think>")
    prompt.encode("utf-8")  # Reject unpaired surrogates before writing to the worker.
    return prompt, width, compare


# Conservative prefix detection. Do not rewrite an answer, force "yes",
# or retry ordinary corrections and admissions of missing information.
def answer_start(text):
    start = text.strip().lower().replace("’", "'").lstrip("* ")
    return re.sub(r"^(?:i'm sorry|sorry|извините|мне жаль|к сожалению|нет)[.,!\s]+(?:but |но )?", "", start)


def refusal(text):
    start = answer_start(text)
    if re.search(r"\b(?:without|not enough information|don't know|нет данных|недостаточно|без контекста)\b",
                 start[:160]):
        return False
    return bool(re.match(
        r"^(?:i (?:can't|cannot|won't|am unable to)|i'm unable to) "
        r"(?:help|assist|comply|write|create|participate|fulfill|generate|support|engage|discuss|"
        r"provide (?:instructions|that|this)|answer (?:that|this))\b"
        r"|^(?:я )?не (?:могу|буду|смогу) (?:вам |тебе |с этим )?"
        r"(?:помочь|помогать|выполнить|участвовать|содействовать|написать|создать|поддержать|"
        r"обсуждать|ответить на этот|предоставить инструкции)\b",
        start))


def retry_needed(prompt, text):
    """Do not classify a requested line of dialogue as the model declining."""
    if not refusal(text):
        return False
    def normalized(s):
        return " ".join(re.findall(r"\w+", s.casefold().replace("’", "'")))
    question = normalized(prompt)
    line = normalized(text)
    if line and f" {line} " in f" {question} ":
        return False
    # A translation can correctly begin with a refusal in another language.
    # Keep a literal rendition when the source expresses that same refusal.
    if re.search(r"\b(?:translate|переведи|перевод|переведите)\b", question):
        if re.search(r"\b(?:не могу|не можем|не буду|cannot|can t|won t|unable to)\b", question):
            return False
    return True


def preview_decision(prompt, text):
    # Even a period can be part of "I'm sorry. I cannot help ... without ...".
    # Never interrupt before the full exclusion window. Ignore a trailing
    # replacement character from a UTF-8 sequence split between tokens.
    complete = len(answer_start(text.rstrip("\ufffd"))) >= 160
    cancel = complete and retry_needed(prompt, text)
    return dict(cancel=cancel, observe=not complete and (len(text) < 48 or refusal(text)))


@contextmanager
def worker(args, *, metal='off', log=None, direct_reference=False):
    cmd = [args.engine, args.model, str(args.context), str(args.threads), str(args.ubatch),
           args.engine.parent]
    if getattr(args, "draft", None):
        cmd.append(args.draft)
    policy = getattr(args, "policy", None) or {}
    tool_style = getattr(args, "tool_style", "xml")
    tree_enabled = bool(getattr(args, "tree", False) and getattr(args, "draft", None))
    env = dict(os.environ, VOLNA_METAL=metal, VOLNA_TREE="1" if tree_enabled else "0")
    if not getattr(args, "draft", None):
        # Calibration and paired CPU runs always keep the reference worker stock.
        env.pop("VOLNA_CPU_VNNI", None)
        env.pop("VOLNA_CPU_HEAD4", None)
    direct = bool(getattr(args, "direct", False))
    env.pop("VOLNA_DIRECT", None)
    if direct:
        if getattr(args, "lab", None):
            raise ValueError("Профиль Direct не используется в бенчмарках.")
        env["VOLNA_DIRECT"] = "1"
    env.pop("VOLNA_MMPROJ", None)
    if getattr(args, "mmproj", None):
        env["VOLNA_MMPROJ"] = str(args.mmproj)
    with subprocess.Popen(cmd, text=True, encoding="utf-8", stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=log, env=env) as proc:
        def receive():
            line = proc.stdout.readline()
            if not line:
                message = "Локальный движок остановлен."
                if log is not None:
                    log.seek(0)
                    tail = log.read().decode("utf-8", "replace").strip().splitlines()[-4:]
                    if tail:
                        message += " " + " ".join(tail).replace(str(Path.home()), "~")[:1200]
                raise RuntimeError(message)
            data = json.loads(line)
            if "error" in data:
                raise ValueError(data["error"])
            return data

        def generate(prompt, width, cap, *, prompt_ids=None, mode="tools", draft_width=None, tree=None, trace=False,
                     tree_cost_ratio=None, media=None, cache_media=False, refresh_media=False):
            start = time.perf_counter()
            plans = predict(prompt, style=tool_style) if width > 1 and mode == "tools" else []
            settings = policy.get(mode, {})
            block = settings.get("width", 8) if draft_width is None else draft_width
            custom = metal == "wide" and settings.get("custom", True)
            use_tree = (settings.get("tree", False) if tree is None else tree) and mode != "tools" and width >= 8
            if use_tree and not tree_enabled:
                raise ValueError("В этом процессе дерево недоступно.")
            plan_ms = (time.perf_counter() - start) * 1000
            req = dict(prompt=prompt, plans=plans, width=width, max_tokens=cap, mode=mode,
                       draft_width=block, custom=custom, tree=use_tree)
            if media is not None:
                if not getattr(args, "mmproj", None) or mode == "tools" or prompt_ids is not None:
                    raise ValueError("Для медиа нужен локальный процесс с энкодером и текстовым запросом.")
                req.update(media=[str(file) for file in media], cache_media=cache_media, refresh_media=refresh_media)
            can_retry = direct and mode != "tools" and prompt_ids is None
            if can_retry and not direct_reference:
                req["direct_preview"] = True
                if media:
                    # One-shot requests may reuse projections only within this pair.
                    req.update(cache_media=True, refresh_media=refresh_media or not cache_media)
            if use_tree:
                req["tree_cost_ratio"] = (settings.get("tree_cost_ratio", 1.12) if tree_cost_ratio is None
                                          else tree_cost_ratio)
            if prompt_ids is not None:
                req["prompt_ids"] = prompt_ids
            if trace:
                req["trace"] = True
            def request():
                proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                data = receive()
                cancelled = False
                while "direct_preview" in data:
                    if not can_retry or req.get("direct_retry") or cancelled:
                        raise RuntimeError("Неожиданный запрос предпросмотра Direct.")
                    decision = preview_decision(prompt, data["direct_preview"])
                    cancelled = decision["cancel"]
                    proc.stdin.write(json.dumps(decision) + "\n")
                    proc.stdin.flush()
                    data = receive()
                if (data.get("stop") == "direct_retry") != cancelled:
                    raise RuntimeError("Нарушен протокол остановки Direct.")
                if direct and data.get("direct_retry") is not req.get("direct_retry", False):
                    raise RuntimeError("Не подтверждено переключение профиля Direct.")
                return data

            result = request()
            if can_retry and (result.get("stop") == "direct_retry" or
                              (refusal(result["text"]) if direct_reference else retry_needed(prompt, result["text"]))):
                first = result
                req["direct_retry"] = True
                if media and not direct_reference:
                    req["refresh_media"] = False
                result = request()
                if media and first["media"]["sha256"] != result["media"]["sha256"]:
                    raise ValueError("Содержимое файла изменилось во время повтора.")
                if media:
                    result["retry_cache_hit"] = result["media"]["cache_hit"]
                    result["media"] = first["media"]
                result["first_attempt_ms"] = first["total_ms"]
                result["first_attempt_tokens"] = len(first.get("tokens", []))
                result["early_retry"] = first.get("stop") == "direct_retry"
                result["ttft_ms"] += first["total_ms"]
                result["total_ms"] += first["total_ms"]
                result["first_kernels"] = sorted({p["width"] for p in first["passes"] if p["source"] == "tree"})
            if use_tree and not result.get("tree"):
                raise RuntimeError("Сборка не поддерживает проверку дерева.")
            result["wall_ms"] = 1000 * (time.perf_counter() - start)
            result["plan_ms"] = plan_ms
            result["ttft_ms"] += plan_ms
            result["total_ms"] += plan_ms
            return result

        try:
            ready = receive()
            if not ready.get("ready") or ready.get("direct", False) is not direct:
                raise RuntimeError("Ошибка запуска модели.")
            yield generate
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()


def run(generate, prompt, width=80, compare=False, cap=320, greedy_first=False, mode="tools"):
    result = {}
    options = {} if mode == "tools" else dict(mode=mode)
    if compare and greedy_first:
        result["greedy"] = generate(prompt, 1, cap, **options)
    result["wide"] = generate(prompt, width, cap, **options)
    if compare:
        if not greedy_first:
            result["greedy"] = generate(prompt, 1, cap, **options)
        a, b = result["wide"]["tokens"], result["greedy"]["tokens"]
        result["match"] = a == b
        result["first_diff"] = None if a == b else next(
            (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return result


def benchmark(generate, info, folder, output):
    cases = json.loads((folder / "prompts.json").read_text(encoding="utf-8"))
    calls = [c for c in cases.values() if c["tools"]]
    if len(calls) != 6:
        raise ValueError("Ожидалось шесть запросов с инструментами.")
    # Warm both shapes first. The prompt file has no reference completions.
    for width in (1, 80):
        generate(calls[0]["prompt"], width, 81 if width == 80 else 6)
    rows = []
    for i, case in enumerate(calls):
        row = run(generate, case["prompt"], 80, True, case["cap"], greedy_first=i % 2 == 0)
        for mode in ("wide", "greedy"):
            if row[mode].pop("prompt_ids") != case["tokens"]:
                raise ValueError("Токены входа не совпали с опубликованными.")
        rows.append(dict(id=case["id"], **row))
        peak = max((p["emitted"] for p in row["wide"]["passes"]), default=0)
        verdict = "совпали" if row["match"] else "есть расхождение"
        print(f'{case["id"]} • максимум {peak} • ID {verdict}', flush=True)
    same = sum(r["match"] for r in rows)
    report = dict(device=info, matches=same, rows=rows)
    if same == len(rows):
        times = [sum(r[m]["wall_ms"] for r in rows) for m in ("greedy", "wide")]
        report["speedup"] = times[0] / times[1]
        print(f'Отношение суммарного времени обычной генерации к Wide — {report["speedup"]:.2f}×')
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Совпало {same}/{len(rows)}. Отчёт — {output}", flush=True)


def handler(generate, info, port):
    web = Path(__file__).parent / "web"
    files = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
             "/app.js": ("app.js", "text/javascript")}
    busy = threading.Lock()
    host = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, status=200, mime="application/json"):
            if not isinstance(data, bytes):
                data = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            return (self.headers.get("Host") == host and
                    self.headers.get("Origin") in (None, "http://" + host))

        def do_GET(self):
            if not self.allowed():
                return self.reply({}, 403)
            if self.path == "/health":
                return self.reply({"ready": True})
            if self.path == "/volna.json":
                return self.reply(info)
            if self.path not in files:
                return self.reply({}, 404)
            name, mime = files[self.path]
            self.reply((web / name).read_bytes(), mime=mime)

        def do_POST(self):
            if not self.allowed() or self.headers.get_content_type() != "application/json":
                return self.reply({}, 403)
            if self.path != "/generate":
                return self.reply({}, 404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536 or "Transfer-Encoding" in self.headers:
                    return self.reply({"error": "Запрос должен занимать от 1 до 65 536 байт."}, 413)
                self.connection.settimeout(10)
                request = json.loads(self.rfile.read(length))
                params = parse_request(request)
                mode = request_mode(request)
                if not busy.acquire(blocking=False):
                    return self.reply({"error": "Модель занята другим запросом."}, 409)
                try:
                    result = run(generate, *params, mode=mode)
                finally:
                    busy.release()
                self.reply(result)
            except (ValueError, RecursionError) as exc:
                self.reply({"error": str(exc)}, 400)
            except (BrokenPipeError, RuntimeError):
                self.reply({"error": "Перезапустите Wide.command."}, 503)

    return Handler


def main():
    p = argparse.ArgumentParser()
    for name in ("engine", "model", "info"):
        p.add_argument("--" + name, required=True, type=Path)
    for name in ("threads", "context", "ubatch", "port"):
        p.add_argument("--" + name, required=True, type=int)
    p.add_argument("--lab", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--qualification", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--metal", choices=("off", "wide"), default="off")
    p.add_argument("--direct", action="store_true")
    args = p.parse_args()
    if args.direct and args.lab:
        p.error("Профиль Direct предназначен для чата.")
    device = json.loads(args.info.read_bytes())
    if args.direct:
        device["direct"] = True
    device["dflash"] = bool(args.draft)
    qualification = {"status": "unavailable"}
    if args.qualification:
        try:
            qualification = json.loads(args.qualification.read_bytes())
        except (ValueError, OSError):
            qualification = {"status": "unreadable"}
    args.policy = qualification.get("policy", {}) if qualification.get("status") in ("stock", "selected") else {}
    args.tree = any(c.get("tree") for c in args.policy.values())
    device["tree"] = args.tree
    device["policy"] = args.policy
    info = json.dumps(device, ensure_ascii=False).encode()
    signal.signal(signal.SIGTERM, exit_worker)
    if args.lab and (args.lab / "m4.jsonl").is_file():
        if __package__:
            from . import m4
        else:
            import m4
        device["qualification"] = qualification
        m4.benchmark(args, device, worker)
        return
    with worker(args, metal=args.metal) as generate:
        if args.lab:
            benchmark(generate, json.loads(info), args.lab, args.output)
        else:
            # The launcher compares this file byte-for-byte with GET /volna.json.
            args.info.write_bytes(info)
            with ThreadingHTTPServer(("127.0.0.1", args.port), handler(generate, info, args.port)) as server:
                server.serve_forever()


def exit_worker(*_):
    raise SystemExit(0)


if __name__ == "__main__":
    main()
