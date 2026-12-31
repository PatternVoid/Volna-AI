"""Check Volna results and external iPhone tables in memory. No GPU or network required."""
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean
import sys
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
MAC = HERE / "m4-max"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import chart
import iphone
from xeon import tables as cpu_tables
from macbench import consistency, measure, report, schema
from public_cli import tools


# Public labels and the two-decimal ratios quoted for this release.
TARGETS = {
    "text": ("LFM3-1.7B", "1.52×"),
    "vl": ("LFM3-VL-2B", "1.37×"),
    "omni": ("LFM3-Omni-2B", "1.10×"),
}
DEVICE = dict(chip="Apple M4 Max", device="MacBook Pro", gpu_cores=32, ram_gb=36, macos=27)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(path, expected):
    require(path.read_text(encoding="utf-8") == expected, f"{path.name} differs from the rebuilt file")


def check_blocks(blocks):
    seen = {}
    for block in blocks:
        proof = block["metal"]
        draft = block["mode"] != "greedy"
        require(proof["gpu"] == DEVICE["chip"] and proof["metal_log"] and proof["gpu_verified"]
                and proof["gpu_layers"] == proof["total_layers"] > 0 and proof["dflash"] is draft
                and (("tree8" in proof["kernels"]) if draft else not proof["kernels"]),
                "inconsistent Metal details")
        for row in block["rows"]:
            case, sig, count = row["case"], row["signature"], row["tokens"]
            require(row["lang"] == case.split("_")[0] and re.fullmatch("[0-9a-f]{64}", sig)
                    and type(count) is int and 2 <= count <= measure.CAP
                    and seen.setdefault(case, (sig, count)) == (sig, count),
                    f"{case} does not match Original")
            require(0 < row["decode_ms"] <= row["wall_ms"] - row["ttft_ms"]
                    and row["ttft_ms"] >= 0, f"invalid timing for {case}")


def rebuild(family):
    folder = MAC / f"{family}-original"
    details = json.loads((folder / "details.json").read_text(encoding="utf-8"))
    check_blocks(details["blocks"])
    data, temps = measure.summarize(DEVICE, "standard", details["blocks"], family=family, variant="original")
    schema.validate(data)
    consistency.check(data)
    require(data["power"] == "ac" and data["low_power"] is False
            and all(row["thermal_max"] == 0 for row in data["runs"]), "unexpected test conditions")
    require(details["summary"] == data and details["temperatures"] == temps,
            "embedded summary or sensor series differs from the measured blocks")
    compare(folder / "share.json", json.dumps(data, indent=2, allow_nan=False) + "\n")
    compare(folder / "report.html", report.render(data, temps))
    return data, details["blocks"]


def ratio(row, original):
    return f'{row["tps"] / original["tps"]:.2f}×'


def table_rows(name, runs):
    """The release tables use full summary precision for timings and temperatures."""
    for row in runs:
        mode = schema.MODE_LABELS[row["mode"]]
        prefix = f"| {name} | {mode} | "
        speed = ("tps", "en_tps", "ru_tps", "ttft_ms", "wall_ms")
        sensors = ("temp_start_c", "temp_end_c", "temp_peak_c", "gpu_watts", "joules_1k", "gpu_top_pct")
        yield (prefix + " | ".join(f"{row[k]:.2f}" for k in speed)
               + f' | {ratio(row, runs[0])} | {row["tokens"]} | {row["matches"]}/{row["responses"]} |')
        yield (prefix + " | ".join("—" if row[k] is None else f"{row[k]:.2f}" for k in sensors)
               + " | Nominal |")


def readme_rows():
    """Ignore emphasis and surrounding prose, retaining the dataset of each linked row."""
    rows = {}
    for line in (HERE.parent / "README.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
        link = re.search(r"\[([^]]+)\]\(([^)]+)\)", cells[0])
        source = link.group(2) if link else None
        label = cells[0].replace(link.group(), link.group(1)) if link else cells[0]
        if source and source.startswith("benchmarks/tool-calls/"):
            label = source
        if (label.startswith("LFM3-") and " · " in label) or label.startswith("benchmarks/tool-calls/"):
            require(label not in rows, f"duplicate README row for {label}")
            rows[label] = (source, cells[1:])
    return rows


def check_prose(rows, family, name, blocks):
    """Round only for display. Use the combined elapsed time for decode throughput."""
    runs = []
    reference = {r["case"]: r["signature"] for b in blocks if b["mode"] == "greedy"
                 for r in b["rows"] if r["lang"] == "en"}
    for mode in schema.modes(family):
        samples = [r for b in blocks if b["mode"] == mode for r in b["rows"] if r["lang"] == "en"]
        matches = sum(r["signature"] == reference[r["case"]] for r in samples)
        require(matches == len(samples) == 12, f"{mode} needs 12 exact English replies")
        runs.append(dict(tps=1000 * sum(r["tokens"] - 1 for r in samples) / sum(r["decode_ms"] for r in samples),
                         ttft=mean(r["ttft_ms"] for r in samples), wall=mean(r["wall_ms"] for r in samples),
                         exact=f"{matches}/{len(samples)}"))
        if mode == "greedy":
            continue
        label = f"{name} · {schema.MODE_LABELS[mode]}"
        base, run = runs[0], runs[-1]
        expected = [f'{base["tps"]:.1f}', f'{run["tps"]:.1f}', ratio(run, base),
                    f'{base["ttft"]:.1f} → {run["ttft"]:.1f}', f'{base["wall"]:.0f} → {run["wall"]:.0f}',
                    run["exact"]]
        source, cells = rows.pop(label)
        require(source in (None, f"benchmarks/m4-max/{family}-original/details.json") and cells == expected,
                f"README · {label} · expected {expected}")
    return runs[0], runs[-1]


def chart_values(filename, bar_x):
    svg = ET.parse(HERE.parent / "assets" / filename)
    labels = [" ".join("".join(node.itertext()).split()) for node in svg.iterfind(".//{*}text")]
    widths = [float(node.attrib["width"]) for node in svg.iterfind(".//{*}rect") if node.get("x") == bar_x]
    return labels, widths


def check_prose_chart(pairs):
    labels, widths = chart_values("decode-en.svg", "473")
    base, flow = pairs[0]
    rates = [row["tps"] for pair in pairs for row in pair]
    require(labels[1] == ratio(flow, base) and labels[3].replace(" ", "").startswith(flow["exact"] + "exact")
            and labels[4].startswith(f'{flow["wall"]:.0f} ms')
            and labels[-9:] == [value for name, (a, b) in zip(("1.7B", "VL", "Omni"), pairs)
                               for value in (name, f'{a["tps"]:.1f}', f'{b["tps"]:.1f}')]
            and widths == [round(494 * rate / 370, 1) for rate in rates],
            "decode-en.svg differs from the English prose results")


def check_tools(rows, run):
    source = f"benchmarks/tool-calls/{run}.json"
    data = json.loads((HERE.parent / source).read_text(encoding="utf-8"))
    require(data["status"] == "complete" and data["hardware"] == DEVICE and data["model"] == TARGETS["text"][0]
            and data["hashes"]["original"] == tools.HASHES["original"]
            and data["cases"] == list(tools.cases()), f"{source} · wrong setup")
    for role in tools.ROLES:
        proof = data["evidence"][role]
        require(proof["verified"] and proof["gpu_verified"] and proof["gpu"] == DEVICE["chip"]
                and not proof["dflash"] and ("wide80" in proof["kernels"]) == (role == "original_wide80"),
                f"{source} · inconsistent Metal evidence for {role}")
    cases = {c["id"]: len(c["inputs"]) for c in data["cases"] if c["lang"] == "en"}
    blocks = [b for b in data["blocks"] if b["lang"] == "en"]
    require(len(blocks) == 4 and {(b["rep"], b["id"]) for b in blocks}
            == {(rep, key) for rep in (0, 1) for key in cases}, f"{source} · wrong schedule")
    calls = 0
    for block in blocks:
        original, wide = (block["rows"][role] for role in tools.ROLES)
        require(block["match"]["original"] and original["tokens"] == wide["tokens"] > 1
                and all(re.fullmatch("[0-9a-f]{64}", original[k]) and original[k] == wide[k]
                        for k in ("inputs", "signature"))
                and not original["wide80"] and wide["wide80"]
                and all(r["syntax"] and r["valid"] and r["stop"] == "eos"
                        and r["calls"] == cases[block["id"]] and 0 < r["decode_ms"] <= r["wall_ms"]
                        for r in (original, wide)), f'{source} · invalid pair for {block["id"]}')
        calls += wide["calls"]
    stats = tools.summarize(blocks)["original"]
    saved = data["summary"]["en"]["original"]
    require(stats["matches"] == saved["matches"] == 4 and calls == 18
            and all(isclose(value, saved[mode][key], rel_tol=1e-12)
                    for mode in tools.MODES for key, value in stats[mode].items()),
            f"{source} · English summary differs from the pairs")
    base, wide = stats["greedy"], stats["wide80"]
    expected = [f'{base["tps"]:,.2f}', f'{wide["tps"]:,.2f}', ratio(wide, base),
                f'{base["wall_ms"]:.1f} → {wide["wall_ms"]:.1f} ms']
    require(rows.pop(source)[1] == expected, f"README · {source} · expected {expected}")
    if run == "release":
        labels, widths = chart_values("agent-en.svg", "479")
        fraction = wide["wall_ms"] / base["wall_ms"]
        require(labels[1] == ratio(wide, base) and labels[4].startswith(f"−{100 * (1 - fraction):.1f}%")
                and labels[5:9] == ["Original", f'{base["wall_ms"]:.1f} ms', "Wide80", f'{wide["wall_ms"]:.1f} ms']
                and re.search(rf'\b{stats["matches"]}/{len(blocks)} exact\b', labels[9])
                and re.search(rf"\b{calls} calls\b", labels[9])
                and widths == [475, round(475 * fraction, 2)], "agent-en.svg differs from the English release run")


def main():
    docs = (HERE / "README.md").read_text(encoding="utf-8").splitlines()
    rows = readme_rows()
    pairs = []
    items = []
    messages = []
    for family, (name, expected) in TARGETS.items():
        try:
            data, blocks = rebuild(family)
            pairs.append(check_prose(rows, family, name, blocks))
            runs = data["runs"]
            base, _, best = runs
            require(ratio(best, base) == expected, "headline speedup differs")
            for row in table_rows(name, runs):
                require(docs.count(row) == 1, f"expected one README row matching {row}")
            if family == "text":
                # Check the chart bounds even when Python skips chart.py assertions.
                require(all(0 < r[k] <= 370 for r in (base, best) for k in ("tps", "en_tps", "ru_tps")),
                        "value outside the chart scale")
                svg = chart.render(data)
                require(f">{expected}</text>" in svg, "wrong SVG speedup")
                compare(HERE.parent / "assets/decode.svg", svg)
            items.append((data, f"{family}-original/report.html"))
            rates = " · ".join(f'{schema.MODE_LABELS[r["mode"]]} {r["tps"]:.2f}' for r in runs)
            messages.append(f'{name} · {rates} tok/s · {expected} vs Original')
        except (ValueError, KeyError, TypeError, ArithmeticError, OSError, AssertionError) as exc:
            raise ValueError(f"{name} · {exc}") from exc
    compare(MAC / "report.html", report.overview(items))
    cpu_tables.verify(HERE.parent)
    iphone.verify(HERE.parent)
    check_prose_chart(pairs)
    for run in ("release", "nominal", "warm"):
        check_tools(rows, run)
    require(not rows, f"unexpected performance rows in README · {list(rows)}")
    print(*messages, "Verified 216 replies, 3 summaries, 4 HTML reports, both tables and the chart.",
          "English README and both English charts verified. 72/72 exact accelerated prose replies. "
          "Wide80 matched 4/4 batches with 18 calls in each of 3 runs.", sep="\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, IndexError, TypeError, ArithmeticError, ET.ParseError) as exc:
        sys.exit(f"Verification failed · {exc}")
