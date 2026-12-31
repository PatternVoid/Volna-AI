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


def cpu():
    from xeon import overview as x

    def row(title, group, lab=False):
        a, b = group["original"], group["volna"]
        n, match = group["pairs"], group["matches"]
        def compare(key):
            return f'{a[key]:.1f} → {b[key]:.1f}'
        ratio = f'{group["speedup"]:.2f}×' if match == n else "—"
        result = [title, f'{a["decode_tps"]:.1f}', f'{b["decode_tps"]:.1f}', ratio,
                  compare("ttft_ms"), compare("wall_ms"), f"{match}/{n}"]
        if not lab:
            result.extend(["—" if b["valid"] is None else f'{b["valid"]}/{n}', f'{b["eos"]}/{n}'])
        return result

    headers = ("Task", "Original tok/s", "Volna tok/s", "Ratio", "First token ms",
               "To stop ms", "Exact")
    tables = []
    lab = x.lab_reports()
    for variant, label in x.WEIGHTS.items():
        by_lang = x.matrix_report(variant)
        for lang, language in x.LANGS.items():
            rows = [row(name, by_lang[lang][k]) for k, name in x.TASKS.items()]
            groups = by_lang[lang]
            exact = sum(g["matches"] for g in groups.values())
            differences = [name for k, name in x.TASKS.items() if groups[k]["matches"] != groups[k]["pairs"]]
            notice = (f'<p class="warn">{exact}/26 pairs matched. We omitted ratios where outputs differed '
                      f'({", ".join(differences)}).</p>') if differences else '<p>26/26 pairs matched.</p>'
            tables.append(f'<div class="cpu-grid {variant} {lang}"><h3>{label} · {language}</h3>'
                          + notice + _table(headers + ("Passed", "EOS"), rows) + "</div>")
        rows = [row(name, lab[variant][key], True) for key, name in x.LAB.items()]
        tables.append(f'<div class="cpu-lab {variant}"><h3>Ubuntu.command · {label} · Four rounds</h3>'
                      + '<p>Fixed mix of English and Russian prompts. All 56 pairs matched. '
                        'All 24 proposed batches passed the argument checks, with 124 calls per mode.</p>'
                      + _table(headers, rows) + "</div>")
    return "".join(tables)


def iphone_comparison():
    """Use the same source rows for the report, chart labels and speedup table."""
    import iphone

    cards = []
    rows = list(iphone.rows())
    ceiling = max(float(row[4]) for row in rows)
    for device, model, bench, plain, draft, gain, _ in rows:
        bars = []
        for label, value in (("No draft", plain), ("DFlash2", draft)):
            width = 100 * float(value) / ceiling
            bars.append(f'<div class="phone-rate"><span>{label}</span>'
                        f'<span class="track"><i style="width:{width:.3f}%"></i></span>'
                        f'<b>{value}</b></div>')
        cards.append(f'<article><h3>{escape(device)} <span>{gain}</span></h3>'
                     f'<small>{escape(model)} · {escape(bench)}</small>{"".join(bars)}</article>')

    pm = iphone.PRIVATE_MIND
    independent = [(pm["device"], r["model"], f'≈{r["approx_tps"]} tok/s',
                    r["first_token_seconds"].replace("~", "≈") + " s") for r in pm["rows"]]
    return dict(phone_cards="".join(cards),
                device_table=_table(("Task", "Tokens", "Original tok/s", "Volna tok/s", "Decode gain",
                                     "Request ms", "Full gain"), list(iphone.device_rows())),
                phone_table=_table(("Phone", "Model", "Benchmark", "No draft tok/s", "DFlash2 tok/s",
                                    "Speedup", "DFlash2 greedy tok/s"), rows),
                private_mind=_table(("Phone", "Model", "Decode", "First token"), independent),
                liquid_source=escape(iphone.LIQUID["source"]), liquid_method=escape(iphone.LIQUID["method"]),
                private_source=escape(pm["source"]))
