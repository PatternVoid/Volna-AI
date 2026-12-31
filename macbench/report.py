"""Self-contained Mac benchmark report. Render even when upload checks would fail."""
from html import escape
import math

from macbench import schema

_NAMES = schema.MODE_LABELS
_COLORS = {"greedy": "#536882", "fast": "#195bcd", "flow": "#007563", "fusion": "#195bcd", "spark": "#007563"}
_DASHES = {"greedy": "3 5", "fast": "8 4", "flow": "none", "fusion": "8 4", "spark": "none"}
_VARIANTS = {"original": "Stock weights", "heretic": "Heretic weights"}
_POWER = {"ac": "AC power", "battery": "Battery", "mixed": "Power source changed",
          "unknown": "Unknown power source"}
_STATES = ("Nominal", "Fair", "Serious", "Critical")
_NA = '<span class="na" aria-label="Unavailable">—</span>'
_TASKS = {"prose": "Prose", "math": "Math", "python": "Python", "table": "Tables",
          "json": "JSON", "calls": "Tool calls"}

_STYLE = """
:root { color-scheme:light; --ink:#132b43; --muted:#51667b; --line:#d8e2eb; --green:#006758; --amber:#8c400d }
* { box-sizing:border-box }
body { margin:0; background:#f0f5fa; color:var(--ink); font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
       font-variant-numeric:tabular-nums; -webkit-print-color-adjust:exact; print-color-adjust:exact }
main { margin:clamp(0px,3vw,42px) auto; background:white; max-width:1120px; padding:26px clamp(18px,4vw,46px);
       border:1px solid var(--line); border-radius:22px }
header, .brand, .summary, .status, .legend { display:flex; align-items:center; flex-wrap:wrap; gap:10px }
header, .summary { justify-content:space-between }
header { padding-bottom:19px; border-bottom:1px solid var(--line) }
.brand { font-size:21px; font-weight:720; letter-spacing:-.6px }
.brand span { border-left:1px solid var(--line); padding-left:12px; font-size:15px; color:var(--muted); font-weight:530; letter-spacing:0 }
.model, footer, .kicker { color:var(--muted); font-size:13px }
.model, .kicker { font-weight:600 }
h1,h2,p,figure,ul { margin:0 }
h1 { font-size:clamp(32px,4vw,44px); line-height:1.14; letter-spacing:-.045em; margin:4px 0 8px }
h2 { font-size:19px; letter-spacing:-.5px; font-weight:650; margin-bottom:5px }
.summary { padding:22px 0 18px }
.summary p, figcaption, .legend, .note { color:var(--muted); font-size:14px }
.score { text-align:right; color:var(--green); font-weight:650; font-size:14px }
.score strong { display:block; font-size:clamp(37px,5vw,53px); letter-spacing:-.045em; line-height:1.12 }
.score.neutral { color:var(--ink) }
.status { color:var(--muted); font-size:13px; gap:8px 22px }
.ok, .bad { display:inline-block; font-weight:650; color:var(--green); background:#def5ed; border-radius:7px; padding:6px 11px }
.bad, .warn { color:var(--amber); background:#fff2de }
.warn { font-size:14px; padding:10px 14px 10px 30px; border-radius:8px; margin-top:14px }
.pair { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:34px; margin:24px 0 }
figure, section, table, footer { break-inside:avoid }
.chart { display:block; width:100%; margin-top:10px; overflow:visible }
.empty { background:#f3f7fb; border-radius:10px; color:var(--muted); padding:24px; margin-top:16px }
.legend { gap:14px; font-size:13px; font-weight:600 }
.legend svg { vertical-align:middle; margin-right:5px }
table { width:100%; border-collapse:collapse; text-align:right; font-size:14px }
td,th { padding:7px 6px; border-bottom:1px solid #e6ecf2 }
thead th { border-bottom:1px solid #c6d4e2; font-size:13px; font-weight:650 }
th:first-child { text-align:left; padding-left:0 }
td:last-child,th:last-child { padding-right:0 }
tbody th, .na { color:var(--muted); font-weight:400 }
.note { background:#f3f7fb; padding:14px 18px; border-radius:10px; font-size:13px }
.note p+p { margin-top:6px }
footer { margin-top:16px; display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap; font-size:12px }
code { font:inherit; font-family:ui-monospace,monospace }
@media screen and (max-width:900px) {
  main { margin:0; border:none; border-radius:0 }
  .pair { gap:18px }
  td, th { font-size:13px; padding:7px 3px }
}
@media screen and (max-width:760px) {
  .pair { grid-template-columns:minmax(0,1fr); gap:24px }
  .chart { max-width:520px }
  main { max-width:600px }
}
@media screen and (max-width:540px) {
  .score { text-align:left; display:flex; align-items:center; gap:12px }
  .summary { gap:14px }
  .brand span,.model { font-size:13px }
  td, th { padding:7px 2px; font-size:clamp(11px,3.2vw,14px) }
  .legend { gap:9px }
  .note { padding:12px }
}
@page { margin:11mm }
@media print {
  main { border:none; padding:0; margin:0 }
  body { background:white }
  h1 { font-size:29px }
  h2 { font-size:15px }
  .score strong { font-size:34px }
  .summary, header { padding:8px 0 }
  .pair { gap:16px; margin:14px 0 }
  td, th, thead th { padding:4px 2px; font-size:10px }
  .note, .warn, .legend, figcaption, .model, .summary p, .status, footer { font-size:10px }
}
"""

_WORKLOAD_STYLE = """
.jump { color:#174da2; font-weight:650; text-underline-offset:3px }
#workloads { margin:28px 0 20px; scroll-margin-top:20px }
#workloads h2 { font-size:24px }
#workloads h3 { margin:20px 0 6px; font-size:16px }
#workloads .warn { padding:10px 14px }
.tasks { overflow-x:auto; margin-bottom:16px }
.tasks table { white-space:nowrap }
.tasks th:first-child { position:sticky; left:0; background:white; padding-right:10px }
.tasks th[scope=row] { color:var(--ink); font-weight:600 }
.tasks td strong { font-weight:650 }
.tasks .gain { color:var(--green); background:#e6f7f2 }
.tasks .issue { color:var(--amber); background:#fff2de }
.tasks .gain,.tasks .issue { text-align:center; font-weight:650; border-radius:4px }
@media print {
  #workloads { break-before:page; margin-top:0 }
  #workloads h2 { font-size:17px }
  #workloads h3 { font-size:13px }
  .tasks { overflow:visible }
  .tasks th:first-child { position:static }
}
"""

_LOGO = """<svg width="34" height="34" viewBox="0 0 40 40" aria-hidden="true">
<rect width="40" height="40" rx="13" fill="#1559d5"/>
<g stroke-width="2.9" stroke-linecap="round" fill="none">
<path d="M7 17C14 17 13 8 20 8S26 17 33 17" stroke="#96f4f5"/>
<path d="M7 24C14 24 13 15 20 15S26 24 33 24" stroke="white"/>
<path d="M7 31C14 31 13 22 20 22S26 31 33 31" stroke="#96d6ff"/>
</g></svg>"""


def _num(n, digits=1):
    if n is None or not math.isfinite(n):
        return _NA
    return f"{n:,.{digits}f}"


def _chart(label, parts):
    return (f'<svg class="chart" viewBox="0 0 460 180" role="img" aria-label="{escape(label)}" '
            'font-size="14" fill="#51667b">' + "".join(parts) + "</svg>")


def _speed(rows):
    maximum = max(r["tps"] for r in rows)
    svg = []
    labels = []
    for i, r in enumerate(rows):
        mode = r["mode"]
        y, width = 23 + i*62, 270*r["tps"]/maximum
        value = _num(r["tps"])
        labels.append(f"{_NAMES[mode]} {value}")
        svg.append(f'<text x="0" y="{y+6}" font-size="16" font-weight="600">{_NAMES[mode]}</text>'
                   f'<rect x="84" y="{y-14}" width="270" height="28" rx="5" fill="#eef3f8"/>'
                   f'<rect x="84" y="{y-14}" width="{width:.2f}" height="28" rx="5" fill="{_COLORS[mode]}"/>'
                   f'<text x="458" text-anchor="end" y="{y+6}" font-size="17" font-weight="650" '
                   f'fill="#132b43">{value}</text>')
    return _chart("Tokens per second. " + ", ".join(labels), svg)


def _temperature(series, modes):
    points = [v for mode in modes for turn in series.get(mode, ()) for v in turn if v is not None]
    if not points:
        return '<p class="empty">No GPU temperature samples were available on this Mac.</p>'
    count = max(len(series.get(m, ())) for m in modes)
    lo = math.floor(min(points)/10)*10
    step = max(5, math.ceil((max(points)-lo)/20)*5)
    hi = lo+step*4
    svg = []
    for j in range(5):
        y = 20+30*j
        svg.append(f'<text x="35" y="{y+5}" text-anchor="end">{hi-step*j}°</text>'
                   f'<path d="M43 {y} H454" stroke="#d8e2eb"/>')
    description = []
    for turn in range(count):
        first = 49+turn*402/count
        last = first+402/count- (18 if count>1 else 0)
        if turn:
            svg.append(f'<path d="M{first-9} 13v137" stroke="#8295a9" stroke-dasharray="3 3"/>')
        size = max((len(series[m][turn]) for m in modes if len(series.get(m, ())) > turn), default=0)
        if not size:
            continue
        svg.append(f'<text x="{first}" y="167">Start</text>'
                   f'<text x="{last}" y="167" text-anchor="end">{size-1}</text>'
                   f'<text x="{(first+last)/2}" y="167" text-anchor="middle">Round {turn+1}</text>')
        for mode in modes:
            rounds = series.get(mode, ())
            if turn >= len(rounds):
                continue
            color = _COLORS[mode]
            path, marks, temps = [], [], []
            move = True
            for i, temp in enumerate(rounds[turn]):
                if temp is None:
                    move = True
                    continue
                x = first+(last-first)*i/max(1, size-1)
                y = 20+120*(hi-temp)/(hi-lo)
                path.append(f'{"M" if move else "L"}{x:.1f},{y:.1f}')
                move = False
                label = f'{_NAMES[mode]} · Round {turn+1} · {"Reply "+str(i) if i else "Start"} · {_num(temp)} °C'
                marks.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{color}"><title>{label}</title></circle>')
                temps.append(temp)
            if path:
                svg.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" '
                           f'stroke-width="2.4" stroke-dasharray="{_DASHES[mode]}" stroke-linejoin="round"/>')
                svg.extend(marks)
                description.append(f'Round {turn+1} {_NAMES[mode]} {_num(min(temps))} to {_num(max(temps))} °C')
    return _chart("GPU sensor ranges. " + ", ".join(description), svg)


def _legend(modes):
    return '<div class="legend">' + "".join(
        f'<span><svg width="24" height="10" aria-hidden="true"><path d="M0 5h24" stroke="{_COLORS[m]}" '
        f'stroke-width="3" stroke-dasharray="{_DASHES[m]}"/></svg>{_NAMES[m]}</span>'
        for m in modes) + "</div>"


def _table(title, rows, fields):
    headings = "".join(f'<th scope="col" style="color:{_COLORS[m]}">{_NAMES[m]}</th>'
                       for m in (r["mode"] for r in rows))
    body = []
    for name, key, digits in fields:
        cells = []
        for row in rows:
            val = row[key]
            if key == "matches":
                cell = f'{val:d}/{row["responses"]:d}'
            elif key == "thermal_max":
                cell = _STATES[val] if val is not None else _NA
            else:
                cell = _num(val, digits)
            cells.append(f'<td>{cell}</td>')
        body.append(f'<tr><th scope="row">{name}</th>{"".join(cells)}</tr>')
    return (f'<section><h2>{title}</h2><table aria-label="{title}"><thead>'
            f'<tr><th scope="col">Metric</th>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table></section>')


def _warnings(payload, rows, exact, series):
    notes = []
    modes = [r["mode"] for r in rows]
    if not exact:
        notes.append("Some replies differ from Original. Speed ratios are hidden.")
    if payload["power"] != "ac" or payload["low_power"] is not False:
        notes.append("For comparable results, run on AC power with Low Power Mode off.")
    if any(r["thermal_max"] for r in rows):
        notes.append("macOS reported elevated thermal pressure. Speeds may reflect system limits.")
    missing = []
    for key, label in (("thermal_max", "macOS thermal state"), ("gpu_top_pct", "GPU performance state"),
                       ("gpu_watts", "GPU power"), ("joules_1k", "GPU energy")):
        if any(r[key] is None for r in rows):
            missing.append(label)
    if (any(r[key] is None for r in rows for key in ("temp_start_c", "temp_end_c", "temp_peak_c"))
            or any(not series.get(m) for m in modes)
            or any(v is None for m in modes for turn in series.get(m, ()) for v in turn)):
        missing.append("temperature")
    if missing:
        notes.append("Missing readings for " + ", ".join(missing) + ". Gaps are left blank.")
    return '<ul class="warn">' + "".join(f'<li>{item}</li>' for item in notes) + "</ul>" if notes else ""


def _runs(payload):
    family = schema.family_of(payload["model"])
    modes = schema.modes(family)
    by_mode = {r["mode"]: r for r in payload["runs"]}
    if len(payload["runs"]) != len(modes) or set(by_mode) != set(modes):
        raise ValueError("Unexpected benchmark modes")
    rows = [by_mode[m] for m in modes]
    greedy = rows[0]
    count = greedy["responses"]
    exact = count == schema.SUITES[payload["suite"]] and all(
        r["matches"] == r["responses"] == count and r["tokens"] == greedy["tokens"] for r in rows)
    return family, modes, rows, exact


def _workloads(rows, mode):
    """Compare like-for-like decodes only, with independent checks on the outputs."""
    parts = ['<div id="workloads"><h2>Speed by workload</h2>',
             f'<p>Original → Volna on the same weights. Wide80 handles tool calls and {mode} handles the other five tasks. '
             'These measurements are separate from the two-round prose test above.</p>']
    if any(r["valid"] is not None and r["valid"] < r["n"] for r in rows):
        parts.append('<p class="warn"><strong>Some task checks failed.</strong> '
                     'Timings include these attempts. A faster answer can still be incorrect.</p>')
    if any(r["thermal_max"] for r in rows):
        parts.append('<p class="warn">macOS reported elevated thermal pressure during the workload test. '
                     'This can affect speed.</p>')
    if any(r["matches"] < r["n"] for r in rows):
        parts.append('<p class="warn">Some workload replies differed from Original. '
                     'Affected rows show both timings without a speed ratio.</p>')
    headings = ("Task", "Decode · tok/s", "Ratio", "To stop · ms", "Exact", "Passed", "EOS", "Peak °C", "Thermal")
    header = "".join(f'<th scope="col">{label}</th>' for label in headings)
    for lang, title in (("en", "English"), ("ru", "Russian")):
        parts.append(f'<section><h3>{title}</h3><div class="tasks" role="region" aria-label="{title} tasks" '
                     f'tabindex="0"><table aria-label="{title} workload results"><thead><tr>{header}</tr></thead><tbody>')
        for row in rows:
            if row["lang"] != lang:
                continue
            n = row["n"]
            exact = row["matches"] == n
            ratio = f'<td>{_NA}</td>'
            if exact:
                factor = row["tps"] / row["original_tps"]
                color = "gain" if factor >= 1 else "issue"
                ratio = f'<td class="{color}">{factor:.2f}×</td>'
            valid = row["valid"]
            checks = _NA if valid is None else f'{valid:d}/{n:d}'
            mismatch = ' class="issue"' if not exact else ""
            failed = ' class="issue"' if valid not in (None, n) else ""
            thermal = row["thermal_max"]
            state = _STATES[thermal] if thermal is not None else _NA
            parts.append(
                f'<tr><th scope="row">{_TASKS[row["category"]]}</th>'
                f'<td>{_num(row["original_tps"])} → <strong>{_num(row["tps"])}</strong></td>{ratio}'
                f'<td>{_num(row["original_wall_ms"], 0)} → {_num(row["wall_ms"], 0)}</td>'
                f'<td{mismatch}>{row["matches"]:d}/{n:d}</td>'
                f'<td{failed}>{checks}</td>'
                f'<td>{row["completed"]:d}/{n:d}</td><td>{_num(row["peak_c"])}</td><td>{state}</td></tr>')
        parts.append('</tbody></table></div></section>')
    parts.append("""<div class="note">
<p><strong>Ratio</strong> compares decode rates after the first token. Below 1.00× means Original was faster.
<strong>Exact</strong> counts pairs with identical tokens and stop reasons. A single mismatch hides the ratio for that row.</p>
<p><strong>To stop</strong> measures mean time from the prompt to the last token. <strong>EOS</strong> counts Volna replies that ended naturally.
Other replies hit the limit of 320 tokens for calls or 192 for other tasks.</p>
<p><strong>Passed</strong> counts Volna replies that met the task check. Prose is ungraded. Python checks syntax only.
Math checks the requested number. Tables and JSON must contain the requested data in the expected format.
Tool calls must match the expected arguments and order. No functions or generated code were executed.</p>
<p><strong>Peak</strong> is the highest available GPU temperature sampled for Volna. <strong>Thermal</strong> is the highest macOS thermal state across both modes.
Dashes indicate missing or inapplicable values.</p></div></div>""")
    return "".join(parts)


def _badge(exact, extended):
    label = "Prose · " if extended else ""
    if exact:
        return f'<span class="ok">{label}Token IDs matched</span>'
    return f'<span class="bad">{label}Token mismatch</span>'


def render(payload, series):
    """Return an offline HTML document for a completed local run, including mismatches."""
    hw = payload["hardware"]
    family, modes, rows, exact = _runs(payload)
    greedy, _, candidate = rows
    count = greedy["responses"]
    model = escape(payload["model"])
    tasks = payload.get("workloads")
    if tasks:
        model += f' · {_VARIANTS[payload["variant"]]} · Six workloads'
    elif payload["protocol"] == schema.PROTOCOL_V2:
        model += f' · {_VARIANTS[payload["variant"]]} · Text only'
    draft = "DSpark" if family == "omni" else "DFlash2"
    score, throughput = "", '<p class="empty">See the raw timings in the table below.</p>'
    if exact:
        ratio = candidate["tps"]/greedy["tps"]
        score = (f'<div class="score{" neutral" if ratio < 1 else ""}"><strong>{ratio:.2f}×</strong>'
                 f'{_NAMES[candidate["mode"]]} vs. Original</div>')
        throughput = _speed(rows)
    match = _badge(exact, tasks)
    jump = '<a class="jump" href="#workloads">Compare six workloads ↓</a>' if tasks else ""
    low = {True: "Low Power Mode on", False: "Low Power Mode off", None: "Low Power Mode unknown"}
    status = " · ".join((_POWER[payload["power"]], low[payload["low_power"]]))
    details = [escape(hw["device"]), f'{hw["ram_gb"]:d} GiB memory',
               f'{hw["gpu_cores"]:d} GPU cores' if hw["gpu_cores"] else 'GPU core count unavailable',
               f'macOS {hw["macos"]:d}']
    speed = _table("Generation", rows, [
        ("Decode · tok/s", "tps", 1), ("Russian · tok/s", "ru_tps", 1), ("English · tok/s", "en_tps", 1),
        ("First token · ms", "ttft_ms", 1), ("Full reply · ms", "wall_ms", 1),
        ("Output tokens", "tokens", 0), ("Exact replies", "matches", 0)])
    sensors = _table("GPU and thermals", rows, [
        ("Start · °C", "temp_start_c", 1), ("End · °C", "temp_end_c", 1), ("Peak · °C", "temp_peak_c", 1),
        ("GPU power · W", "gpu_watts", 2), ("J / 1k tokens", "joules_1k", 2),
        ("Top state · %", "gpu_top_pct", 1), ("Thermal state", "thermal_max", 0)])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Volna benchmark · {escape(hw['chip'])}</title><style>{_STYLE}{_WORKLOAD_STYLE if tasks else ""}</style></head>
<body><main>
<header><div class="brand">{_LOGO} Volna <span>Mac benchmark</span></div>
<div class="model">{model}</div></header>
<div class="summary"><div><div class="kicker">{escape(payload['suite'].title())} {"prose " if tasks else ""}run · {count:d} replies per mode</div>
<h1>{escape(hw['chip'])}</h1><p>{' · '.join(details)}</p></div>{score}</div>
<div class="status">{match}<span>{status}</span><span>Russian and English · up to 192 tokens per reply</span>{jump}</div>
{_warnings(payload, rows, exact, series)}
<div class="pair">
<figure><h2>Decoding speed</h2><figcaption>Tokens per second after the first token</figcaption>{throughput}</figure>
<figure><h2>GPU temperature · °C</h2>{_legend(modes)}{_temperature(series, modes)}
<figcaption>Median across available Tg sensors at the start and after each reply.</figcaption></figure>
</div>
<div class="pair">{speed}{sensors}</div>
<div class="note"><p>Original generates one token at a time. {_NAMES[modes[1]]} and {_NAMES[modes[2]]} use {draft}. Each mode runs on the same prompts.
Decode speed excludes the first token of each reply. Reply times are averages.</p>
<p>Power covers the whole GPU during measurement. Top state shows the average share of active GPU time in its highest performance state.
Start and end temperatures are round averages. Peak temperature and thermal state show the highest readings.</p></div>
{_workloads(tasks, _NAMES[modes[2]]) if tasks else ""}<footer><span>Volna · {escape(payload['protocol'])}</span><span>Summaries upload automatically unless you use <code>--local</code>.</span></footer>
</main></body></html>
"""


_OVERVIEW_STYLE = """
.scroll { overflow-x:auto; margin-bottom:20px }
.scroll table { min-width:830px; break-inside:auto; white-space:nowrap }
.scroll tbody { break-inside:avoid }
.scroll .group th { border:none; padding:18px 0 5px; white-space:normal }
.group .status { gap:6px 12px; background:#f0f5fa; border-radius:8px; padding:10px 12px }
.group a { color:#174da2; font-size:14px; font-weight:650; text-underline-offset:3px }
.group .ok, .group .bad { padding:3px 7px; margin-left:auto }
.scroll .mode { font-weight:650; padding-left:8px }
.scroll td:last-child { padding-right:8px }
@media print {
  .scroll { overflow:visible }
  .scroll table { min-width:0; font-size:10px }
  .group .status, .group a { font-size:10px }
  .scroll .group th { padding-top:8px }
}
"""


def overview(items):
    """Render one batch of local RU/EN text reports with strictly relative links."""
    bodies = []
    seen = set()
    device = None
    for payload, href in items:
        family, modes, rows, exact = _runs(payload)
        variant = payload.get("variant", "original")
        if (variant not in schema.VARIANTS or href != f"{family}-{variant}/report.html"
                or href in seen):
            raise ValueError("Expected a unique local report for this model and weight variant")
        seen.add(href)
        hw = payload["hardware"]
        if device is None:
            device = hw
        if hw["chip"] != device["chip"] or hw["ram_gb"] != device["ram_gb"]:
            raise ValueError("Expected measurements from the same Mac")
        model = escape(payload["model"])
        suite = escape(payload["suite"].title())
        power = _POWER[payload["power"]]
        if payload["low_power"] is not False:
            power += " · " + ("Low Power Mode" if payload["low_power"] else "Power mode unknown")
        badge = _badge(exact, payload.get("workloads"))
        jump = ""
        if payload.get("workloads"):
            jump = f'<a href="{escape(href)}#workloads">Six workloads →</a>'
        body = [f'<tbody><tr class="group"><th scope="rowgroup" colspan="11"><div class="status">'
                f'<a href="{escape(href)}">{model} · {_VARIANTS[variant]}</a>'
                f'<span>{suite} · {power}</span>{jump}{badge}</div></th></tr>']
        for mode, row in zip(modes, rows):
            speedup = _NA
            if exact and mode != "greedy":
                speedup = f'{row["tps"]/rows[0]["tps"]:.2f}×'
            state = row["thermal_max"]
            cells = [_num(row["tps"]), _num(row["ru_tps"]), _num(row["en_tps"]), speedup,
                     _num(row["temp_start_c"]), _num(row["temp_end_c"]), _num(row["temp_peak_c"]),
                     _num(row["gpu_watts"], 2), _STATES[state] if state is not None else _NA,
                     f'{row["matches"]:d}/{row["responses"]:d}']
            body.append(f'<tr><th class="mode" scope="row" style="color:{_COLORS[mode]}">{_NAMES[mode]}</th>'
                        + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
        bodies.append("".join(body) + "</tbody>")
    if not bodies:
        raise ValueError("A batch must contain at least one report")
    headings = ("Mode", "Tok/s", "RU", "EN", "vs. Original", "Start °C", "End °C", "Peak °C",
                "GPU W", "Thermal", "Exact")
    header = "".join(f'<th scope="col">{name}</th>' for name in headings)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Volna model comparison · {escape(device['chip'])}</title><style>{_STYLE}{_OVERVIEW_STYLE}</style></head>
<body><main>
<header><div class="brand">{_LOGO} Volna <span>Model comparison</span></div>
<div class="model">Text only · Russian and English</div></header>
<div class="summary"><div><div class="kicker">{escape(device['device'])} · {device['ram_gb']:d} GiB memory</div>
<h1>{escape(device['chip'])}</h1>
<p>Select a model to see its timing details and GPU temperature charts.</p></div></div>
<div class="scroll" role="region" aria-label="Model results" tabindex="0">
<table aria-label="Decode speed, GPU temperatures and token agreement">
<thead><tr>{header}</tr></thead>{''.join(bodies)}</table></div>
<div class="note"><p>Decode speed covers all tokens after the first one in each reply. RU and EN show tokens per second.
Original generates one token at a time with the same model and weights. Each ratio uses this baseline. A token mismatch hides the ratios for that run.</p>
<p>GPU temperature shows the average start and end readings and the highest observed sample.
Thermal shows the highest macOS thermal state. Dashes indicate unavailable or inapplicable values.</p></div>
<footer><span>Volna · Mac benchmark</span><span>Offline report</span></footer>
</main></body></html>
"""
