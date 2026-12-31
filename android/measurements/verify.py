"""Check the archived Samsung observations and values quoted in the tables."""
import csv
import json
from pathlib import Path
import sys

from plot import plot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import render


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def read(run):
    data = json.loads((HERE / f"{run}.json").read_text(encoding="utf-8"))
    check(data["suite"] == run and data["hardware"] == "samsung SM-G986B" and
          data["soc"] == "Exynos 990" and data["os"] == "13" and
          data["build"] == "armv8.2-a+dotprod+fp16 / q4_repack=1" and
          data["simulated"] is False and data["threads"] == 4 and data["waitCool"] is True, run)
    for row in data["rows"]:
        for key in ("optimized",) if run == "agent" else ("baseline", "optimized"):
            check(row[key]["repackedQ4"] == 200 and row[key]["gpuLayers"] == 0, "Unexpected backend")
    with (HERE / f"{run}-sensors.csv").open(encoding="utf-8") as f:
        sensors = list(csv.DictReader(f))
    ts = [float(r["seconds"]) for r in sensors]
    check(ts[0] == 0 and all(a < b for a, b in zip(ts, ts[1:])), run + " clock")
    check(sensors[-1]["stage"] == data["status"], run + " termination")
    return data, sensors


def main():
    doc = (HERE / "README.md").read_text(encoding="utf-8")
    check(plot() == (HERE / "temperature.svg").read_text(encoding="utf-8"), "Plot is stale")
    for suite in ("paired", "text"):
        data, sensors = read(suite)
        table = render(data, partial=(suite == "paired")).split("| Task", 1)[1]
        check("| Task" + table in doc, suite + " table is stale")
        if suite == "paired":
            check(len(data["rows"]) == 4 and sum(r["baseline"]["tokens"] for r in data["rows"]) == 580
                  and "failed" not in table and sensors[-1]["android"] == "3"
                  and float(sensors[-1]["skinC"]) == 42.1, "Unexpected thermal stop")
        else:
            check(data["textRestSeconds"] == 45, "Prose cooling")
    agent, sensors = read("agent")
    ids = ("single_ru_truck_eta", "single_en_check_stock", "single_ru_check_stock", "single_en_truck_eta")
    check(agent["status"] == "done" and agent["idleSeconds"] == 30 and
          agent["measuresSpeedup"] is False and tuple(r["id"] for r in agent["rows"]) == ids, "Agent protocol")
    end = -30000
    total = 0
    for r in agent["rows"]:
        m = r["optimized"]
        check(r["offsetMS"] - end >= 29999 and r["afterIdle"] == "лёгкий", "Paused command")
        check(m["valid"] is True and m["reason"] == "eos" and m["verificationPasses"] > 0 and
              0 < m["decodeMS"] < m["elapsedMS"] and "speedup" not in r, "Command check")
        end = r["offsetMS"] + m["elapsedMS"]
        total += m["elapsedMS"]
        check(f'| {r["lang"]} | {m["tokens"]} | {m["elapsedMS"]:.0f} | Light |' in doc, r["id"])
    check(all(r["android"] == "1" and r["usb"] == "true" for r in sensors), "Pressure or power changed")
    ticks = [r for r in sensors if " · RU" in r["stage"] or " · EN" in r["stage"]]
    check(len(ticks) == 4, "Expected four single-command observations")
    active = sensors[sensors.index(ticks[0]):]
    for key, low, high in (("skinC", 36.4, 37.5), ("batteryC", 36.5, 37.5)):
        values = [float(r[key]) for r in active]
        check((values[0], values[-1], min(values), max(values)) == (high, low, low, high), key)
    print(f"Verified Samsung reports, sensor chart and tables. Mean time per command {total / 4000:.2f} s.")


if __name__ == "__main__":
    main()
