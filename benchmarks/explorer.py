"""Build the Volna AI reports from published measurements."""
from argparse import ArgumentParser
from pathlib import Path
from html import escape
import csv
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_tables

HERE = Path(__file__).resolve().parent
FAMILIES = {"text": "LFM3-1.7B", "vl": "LFM3-VL-2B", "omni": "LFM3-Omni-2B"}
VARIANTS = {"original": "Stock", "heretic": "Heretic"}
CATEGORIES = {"prose": "Prose", "math": "Math", "python": "Python", "table": "Tables",
              "json": "JSON", "calls": "Tool calls"}
MODES = {"flow": "Flow", "spark": "Spark", "wide80": "Wide80"}
LANGS = {"en": "English", "ru": "Russian"}


def chart(rows):
    if set(rows) != set(CATEGORIES):
        raise ValueError("Each panel needs all six workloads")
    for row in rows.values():
        for key in ("original_tps", "tps"):
            if not 0 < float(row[key]) < 100000:
                raise ValueError("Rate outside the expected range")
        if row["speedup"] and not math.isclose(float(row["speedup"]), float(row["tps"])/float(row["original_tps"])):
            raise ValueError("Ratio differs from decode rates")
        for side in ("", "original_"):
            for key in ("peak_c", "wall_ms", "ttft_ms", "valid", "completed"):
                value = row[side+key]
                if value and not math.isfinite(float(value)):
                    raise ValueError("Expected a finite value")
    n = sum(int(r["n"]) for r in rows.values())
    exact = sum(int(r["matches"]) for r in rows.values())
    ceiling = max(float(r[k]) for r in rows.values() for k in ("original_tps", "tps"))
    if n != 26 or not 0 < ceiling < 100000:
        raise ValueError("Unexpected group size or rate")
    parts = [f'<p><strong>{exact} / {n} exact replies</strong> · '
             '<span class="key">Original</span> <span class="key hot">Accelerated</span></p>',
             '<div class="scroll"><table><thead><tr><th>Workload</th><th>Decode · tok/s</th>'
             '<th>Ratio</th><th>First token<br>ms</th><th>To stop<br>ms</th><th>Peak<br>°C</th>'
             '<th>Exact</th><th>Checks<br>passed</th><th>Reached<br>EOS</th></tr></thead><tbody>']
    for cat, title in CATEGORIES.items():
        r = rows[cat]
        count = int(r["n"])
        ratio = float(r["speedup"]) if r["speedup"] else None
        status = "warn" if not ratio or ratio < 1 else "ok"
        def num(key, prefix, precision=1):
            return f'{float(r[prefix+key]):.{precision}f}' if r[prefix+key] else "—"
        def pair(key, precision=1, denom=False):
            return "<td>" + "".join('<div>'+num(key, p, precision)+
                    (f"/{count}" if denom and r[p+key] else "")+"</div>" for p in ("original_", "")) + "</td>"
        name = MODES[r["mode"]]
        bars = "".join(f'<div class="bar"><i style="width:{float(r[p+"tps"])/ceiling*100:.3f}%"></i>'
                       f'<span>{num("tps", p)}</span></div>' for p in ("original_", ""))
        val = f"{ratio:.2f}×" if ratio else "—"
        passed = int(r["matches"])
        parts.append(f'<tr><th>{title}<small>{name}</small></th><td>{bars}</td><td class="{status}">{val}</td>'
                     +pair("ttft_ms")+pair("wall_ms",0)+pair("peak_c")+
                     f'<td>{passed}/{count}</td>'+pair("valid",0,True)+pair("completed",0,True)+'</tr>')
    parts.append('</tbody></table></div>')
    elevated = [CATEGORIES[k] for k,r in rows.items() if int(r["thermal_max"] or 0) > 0]
    missing = sum(int(r["missing_temperatures"]) for r in rows.values())
    if elevated:
        parts.append('<p class="warn">Elevated macOS thermal state sampled during '+", ".join(elevated)+'.</p>')
    if missing:
        parts.append(f'<p>Unavailable temperature samples: {missing}. Peaks use available readings.</p>')
    return "".join(parts)


def workloads(data):
    groups = {}
    for r in data:
        g = groups.setdefault((r["family"],r["variant"],r["lang"]),{})
        if r["category"] in g:
            raise ValueError("Duplicate workload")
        g[r["category"]] = r
    if len(data) != 72:
        raise ValueError("This report requires the full release matrix")
    fields, menu, rules, panels = [], [], [], []
    for title,options in (("Model",FAMILIES),("Weights",VARIANTS),("Language",LANGS)):
        items = []
        for index,(key,name) in enumerate(options.items()):
            current = " checked" if index == 0 else ""
            fields.append(f'<input id="pick-{key}" type="radio" aria-label="{title} · {name}" name="{title}"{current}>')
            items.append(f'<label for="pick-{key}">{name}</label>')
            rules.extend([f'#pick-{key}:checked ~ nav [for=pick-{key}]'+'{background:#253e6a;color:#fff;box-shadow:0 1px 3px #050b1a}',
                          f'#pick-{key}:focus-visible ~ nav [for=pick-{key}]'+'{outline:2px solid #6bffec}'])
        menu.append(f'<div><small>{title}</small><div class="tabs">{"".join(items)}</div></div>')
    for f,v,l in groups:
        name = FAMILIES[f]+" · "+VARIANTS[v]+" · "+LANGS[l]
        rules.append(f"#pick-{f}:checked ~ #pick-{v}:checked ~ #pick-{l}:checked ~ #panel-{f}-{v}-{l}"+' {display:block}')
        panels.append(f'<section id="panel-{f}-{v}-{l}" class="panel"><h2>{escape(name)}</h2>'+
                      chart(groups[f,v,l])+'</section>')
    return dict(fields="".join(fields), nav="".join(menu), rules="".join(rules), panels="".join(panels))


PAGES = {
    "mac": dict(title="Volna AI on Mac", tag="APPLE SILICON",
                description="Compare local LFM3 inference on one M4 Max. Explore text, code, tool calls, images and audio across three models with stock or Heretic weights.",
                action="Compare results", target="#reports", guide="#run", guide_label="Test your Mac"),
    "linux": dict(title="Linux CPU results", tag="LINUX x86-64",
                  description="See how LFM3-1.7B performs on one Intel Xeon Gold 5412U using 16 threads and no GPU. Compare stock and Heretic weights in English and Russian.",
                  action="Compare results", target="#cpu", guide="#ubuntu", guide_label="Run on Ubuntu"),
    "iphone": dict(title="Volna on iPhone 15 Pro", tag="A17 PRO · METAL",
                   description="One on-device test. The English passage took 3.27 seconds instead of 5.33. All 964 tokens matched across six English and Russian responses.",
                   action="Compare speeds", target="#iphone", guide="#install-ios", guide_label="Run on iPhone"),
    "community": dict(title="Benchmark your Mac", tag="COMMUNITY",
                      description="Help us find which Macs benefit most from Volna AI. Test text generation with three LFM3 models and compare speed, token agreement and heat.",
                      action="Run the benchmark", target="#run", guide="#results", guide_label="View results")
}


def page(data, route="offline"):
    """Build a standalone comparison or one of the public routes."""
    if route not in (*PAGES, "index", "offline"):
        raise ValueError("Unknown report page")
    active = route if route in PAGES else "mac"
    sections = [active]
    # Preserve /#cpu in existing releases. The root only shows it when targeted.
    if route in ("index", "offline"):
        sections.append("linux")
    if route == "offline":
        sections.append("iphone")
    if active in ("mac", "community"):
        sections.append("run")
    sections.append("privacy")
    body = "".join((HERE/"pages"/(name+".html")).read_text(encoding="utf-8") for name in sections)

    targets = {name: "https://volna.patternvo.id/"+name for name in PAGES}
    if route == "offline":
        targets.update(mac="#reports", linux="#cpu", iphone="#iphone")
    links = []
    for name, label in (("mac", "Mac"), ("linux", "Linux"), ("iphone", "iPhone"), ("community", "Community")):
        current = ' aria-current="page"' if active == name and route != "offline" else ""
        links.append(f'<a href="{targets[name]}"{current}>{label}</a>')

    logo = (HERE.parent/"assets/brand/mark.svg").read_text(encoding="utf-8")
    cover = (HERE.parent/"assets/volna.svg").read_text(encoding="utf-8")
    backdrop = cover[cover.index("<defs>"):cover.index('<g transform="translate(80 47)')]+'</g>'
    content = dict(PAGES[active], links="".join(links), logo=logo, backdrop=backdrop,
                   route="legacy" if route == "index" else route, canonical=active, rules="",
                   community_link="#results" if active == "community" else targets["community"])
    if "mac" in sections:
        content.update(workloads(data), thermal=temperatures(), standard=report_tables.standard(),
                       tools=report_tables.tools(), media=report_tables.media())
    if "linux" in sections:
        content["cpu"] = report_tables.cpu()
    if "iphone" in sections:
        content.update(report_tables.iphone_comparison())
    content["more"] = ('<a href="#phone-method">Method ↓</a>' if active == "iphone" else
                       '<a href="https://github.com/PatternVoid/Volna-AI/releases/latest">Download ↗</a>')
    template = (HERE/"site.html").read_text(encoding="utf-8").replace("{{body}}", body)
    for k, v in content.items():
        template = template.replace("{{"+k+"}}", v)
    if "{{" in template:
        raise ValueError("Unfilled report template")
    return template


def temperatures():
    out = []
    colors = ["#9eb3d4","#ca9cff","#43e7d4"]
    labels = dict(greedy="Original",fast="Fast",flow="Flow",fusion="Fusion",spark="Spark")
    for family,title in FAMILIES.items():
        data = json.loads((HERE/("m4-max/"+family+"-original/details.json")).read_bytes())
        out.append(f'<article><h3>{title}</h3><svg width="100%" viewBox="0 0 324 170" role="img" aria-label="{title} GPU temperature in two rounds">')
        for tick in (50,60,70,80,90):
            y = (90-tick)*3+16
            out.append(f'<text fill="#a9c0da" font-size="11" y="{y+3}" x="0">{tick}°</text><path d="M29 {y}H322" stroke="#304265"/>')
        legend=[]
        for num,row in enumerate(data["summary"]["runs"]):
            mode = row["mode"]
            name, color = labels[mode], colors[num]
            for rep, temps in enumerate(data["temperatures"][mode]):
                path,op = "","M"
                for i,temp in enumerate(temps):
                    if temp is None:
                        op = "M"
                        continue
                    path += f"{op}{30+rep*151+i*11.5:.1f} {(90-temp)*3+16:.1f} "
                    op = "L"
                out.append(f'<path fill="none" stroke="{color}" stroke-width="2.6" d="{path}"/>')
            legend.append(f'<tr><th style="color:{color}">{name}</th><td>{row["temp_peak_c"]:.1f}°</td><td>{row["gpu_watts"]:.1f}</td><td>{row["joules_1k"]:.1f}</td></tr>')
        out.append('<g font-size="11" fill="#b2c9e8"><text x="76" y="158">Round 1</text><text x="226" y="158">Round 2</text></g></svg>'
                   '<table><tr><th>Mode</th><th>Peak</th><th>W</th><th>J / 1k</th></tr>'+''.join(legend)+'</table></article>')
    return "".join(out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    parser.add_argument("report",type=Path)
    parser.add_argument("--site", action="store_true", help="Write the web pages to a new directory")
    args = parser.parse_args()
    with args.summary.open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    if args.site:
        pages = {route: page(rows, route) for route in ("index", *PAGES)}
        args.report.mkdir()
        for route, html in pages.items():
            (args.report/(route+".html")).write_text(html, encoding="utf-8")
    else:
        html = page(rows)
        with args.report.open("x", encoding="utf-8") as f:
            f.write(html)
