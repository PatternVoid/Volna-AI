"""Static, offline benchmark tables for the Volna site."""
from html import escape
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _read(path):
    return json.loads((_HERE / path).read_bytes())


def _table(headers, rows):
    parts = ['<section><div class="scroll"><table><thead><tr>']
    parts.extend(f'<th scope="col">{escape(h)}</th>' for h in headers)
    parts.append("</tr></thead><tbody>")
    for label, *values in rows:
        parts.append(f'<tr><th scope="row">{escape(label)}</th>')
        parts.extend(f"<td>{escape(v)}</td>" for v in values)
        parts.append("</tr>")
    parts.append("</tbody></table></div></section>")
    return "".join(parts)


def standard():
    rows = []
    for family, model, mode in (("text", "LFM3-1.7B", "flow"), ("vl", "LFM3-VL-2B", "flow"),
                                ("omni", "LFM3-Omni-2B", "spark")):
        data = _read(f"m4-max/{family}-original/share.json")
        runs = {r["mode"]: r for r in data["runs"]}
        for key, label in (("greedy", "Original"), (mode, mode.title())):
            r = runs[key]
            rows.append((model, label, f'{r["en_tps"]:.2f}', f'{r["ru_tps"]:.2f}',
                         f'{r["ttft_ms"]:.2f}', f'{r["wall_ms"]:.2f}',
                         f'{r["matches"]:d}/{r["responses"]:d}'))
    return _table(("Model", "Mode", "EN tok/s", "RU tok/s", "Mean TTFT (ms)",
                   "Mean time to stop (ms)", "Exact"), rows)


def tools():
    rows = []
    for snapshot, name in (("release", "Release"), ("warm", "Warm"), ("nominal", "Nominal")):
        summary = _read(f"tool-calls/{snapshot}.json")["summary"]
        for lang in ("en", "ru"):
            item = summary[lang]["original"]
            a, b = item["greedy"], item["wide80"]
            n = b["count"]
            exact = item["matches"] == n == a["count"]
            ratio = f'{b["tps"]/a["tps"]:.2f}×' if exact and b["valid"] == n else "—"
            rows.append((name, lang.upper(), f'{a["tps"]:,.2f}', f'{b["tps"]:,.2f}', ratio,
                         f'{a["wall_ms"]:.2f}', f'{b["wall_ms"]:.2f}',
                         f'{item["matches"]:d}/{n:d}', f'{b["valid"]:d}/{n:d}'))
    return _table(("Run", "Language", "Original tok/s", "Wide80 tok/s", "Decode speedup",
                   "Original ms/batch", "Wide80 ms/batch", "Exact", "Valid Wide80 batches"), rows)


def media():
    data = _read("media/summary.json")["rows"]
    index = {(r["family"], r["variant"], r["group"], r["mode"]): r for r in data}
    rows = []
    for family, model in (("vl", "LFM3-VL-2B"), ("omni", "LFM3-Omni-2B")):
        for group, kind in (("image", "Image"), ("audio", "Audio"), ("mixed", "Image + audio")):
            if family == "vl" and group != "image":
                continue
            for variant, weights in (("original", "Stock"), ("heretic", "Heretic")):
                modes = [index[family, variant, group, key]
                         for key in ("original", "tree8", "tree15", "adaptive")]
                matches = sum(r["matches"] for r in modes[1:])
                count = sum(r["requests"] for r in modes[1:])
                rates = [f'{r["decode_tps"]:.2f}' for r in modes]
                rows.append((model, weights, kind, *rates, f"{matches:d}/{count:d}"))
    return _table(("Model", "Weights", "Input", "Original tok/s", "Tree 8 tok/s",
                   "Tree 15 tok/s", "Adaptive tok/s", "Exact (3 tree modes)"), rows)
