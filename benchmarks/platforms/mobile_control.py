"""Check the separate phone control runs and their sanitized Markdown tables."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "mobile-control.json"
PAGE = HERE / "MOBILE_CONTROL.md"
BATCH = ("ru_truck_eta", "en_truck_eta", "ru_check_stock", "en_check_stock")
SINGLE = ("ru_truck_eta", "en_check_stock", "ru_check_stock", "en_truck_eta")


def check(ok):
    if not ok:
        raise ValueError("Unexpected mobile control result")


def project(iphone, samsung, sensors):
    """Project only fixed task labels, counts, checks and durations from local records."""
    result = {}
    for device, path, tasks in (("iphone", iphone, BATCH), ("samsung", samsung, SINGLE)):
        d = json.loads(path.read_bytes())
        ios = device == "iphone"
        check(d["status"] == "done" and not d.get("error") and d["simulated"] is False
              and d["treeWidth"] == 8 and not d["reverse"] and len(d["rows"]) == 4)
        if ios:
            check(d["hardware"] == "iPhone 15 Pro" and d["backend"] == "Apple A17 Pro GPU"
                  and d["suite"] == "tools")
        else:
            check(d["hardware"] == "samsung SM-G986B" and d["soc"] == "Exynos 990"
                  and d["suite"] == "agent" and d["threads"] == 4 and d["idleSeconds"] == 30
                  and d["measuresSpeedup"] is False)
        result[device] = []
        for task, row in zip(tasks, d["rows"]):
            check(row["id"] == (task if ios else "single_" + task) and row["mode"] == "Wide80")
            out = dict(task=task, tokens=row["optimized"]["tokens"])
            if ios:
                check(row["exact"] is True and not row.get("firstDifference"))
                out["exact"] = True
            else:
                check("baseline" not in row and row["afterIdle"] == "норма")
            for k in (("baseline", "optimized") if ios else ("optimized",)):
                m = row[k]
                check(m["tokens"] == out["tokens"] and m["reason"] == "eos" and m["valid"] is True
                      and m["thermalStart"] == m["thermalEnd"] == "норма")
                check((m["gpuLayers"] == m["totalLayers"] == 31) if ios else
                      (m["gpuLayers"] == 0 and m["repackedQ4"] == 200))
                check(m["verificationPasses"] == (0 if k == "baseline" else 2 if ios else 1))
                out[k] = {a: round(m[b] * 1000) for a, b in
                          (("decode_us", "decodeMS"), ("request_us", "elapsedMS"))}
            out.update(valid=True, thermal="nominal")
            result[device].append(out)
    with sensors.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    check(rows[-1]["stage"] == "done" and all(r["usb"] == "true" and r["android"] == "0" for r in rows))
    result["samples"] = len(rows)
    for key in ("skinC", "batteryC"):
        vals = [float(r[key]) for r in rows]
        result[key] = dict(first=vals[0], minimum=min(vals), maximum=max(vals), last=vals[-1])
    return result


def render(data):
    check(set(data) == {"iphone", "samsung", "samples", "skinC", "batteryC"})
    tables = []
    for key, tasks in (("iphone", BATCH), ("samsung", SINGLE)):
        items = data[key]
        ios = key == "iphone"
        check([r["task"] for r in items] == list(tasks))
        lines = []
        for task, item in zip(tasks, items):
            check(set(item) == {"task", "tokens", "valid", "thermal", "optimized"} |
                  ({"exact", "baseline"} if ios else set()))
            check(item["valid"] is True and item["thermal"] == "nominal")
            truck = "truck" in task
            n = item["tokens"]
            check(n == ((150 if truck else 140) if ios else (30 if truck else 35)))
            for mode in (("baseline", "optimized") if ios else ("optimized",)):
                m = item[mode]
                check(set(m) == {"decode_us", "request_us"} and
                      all(type(v) is int for v in m.values()) and 0 < m["decode_us"] < m["request_us"])
            b = item["optimized"]
            lang = task[:2].upper()
            description = "Truck arrival" if truck else "Inventory"
            if ios:
                check(item["exact"] is True)
                a = item["baseline"]
                x, y = [(n - 1) * 1e6 / t["decode_us"] for t in (a, b)]
                lines.append(f"| {description} | {lang} | {5 if truck else 4} | {x:.1f} → {y:.1f} | "
                             f"{y/x:.2f}× | {a['request_us']/1000:.0f} → {b['request_us']/1000:.0f} | "
                             f"{a['request_us']/b['request_us']:.2f}× |")
            else:
                lines.append(f"| {description} | {lang} | {n} | {b['request_us']/1000:.0f} |")
        tables.append("\n".join(lines))
    skin, battery = data["skinC"], data["batteryC"]
    for sensor in (skin, battery):
        check(set(sensor) == {"first", "minimum", "maximum", "last"})
        check(all(sensor["minimum"] <= sensor[k] <= sensor["maximum"] for k in ("first", "last")))
    ms = [i["optimized"]["request_us"]/1000 for i in data["samsung"]]
    return tables + [f"**{mean(ms)/1000:.2f} seconds per command**",
                     f"{data['samples']} samples",
                     f"{skin['minimum']:.1f}–{skin['maximum']:.1f} °C",
                     f"{battery['minimum']:.1f}–{battery['maximum']:.1f} °C"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", nargs=3, type=Path, metavar=("IPHONE", "SAMSUNG", "SENSORS"))
    args = parser.parse_args()
    data = json.loads(SNAPSHOT.read_bytes())
    if args.compare:
        check(data == project(*args.compare))
    doc = PAGE.read_text(encoding="utf-8")
    check(all(doc.count(part) == 1 for part in render(data)))
    print("Checked four paired iPhone batches, four Samsung commands and the sensor ranges.")
