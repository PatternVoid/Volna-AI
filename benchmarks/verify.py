"""Recalculate the archived Mac results in memory. No GPU or network required."""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
MAC = HERE / "m4-max"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import chart
from macbench import consistency, measure, report, schema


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
    return data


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


def main():
    docs = (HERE / "README.md").read_text(encoding="utf-8").splitlines()
    items = []
    messages = []
    for family, (name, expected) in TARGETS.items():
        try:
            data = rebuild(family)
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
    print(*messages, "Verified 216 replies, 3 summaries, 4 HTML reports, both tables and the chart.", sep="\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"Verification failed · {exc}")
