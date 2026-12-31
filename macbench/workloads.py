"""Run the paired matrix under the existing benchmark lock. Keep raw files local."""
import json
import time

from . import schema, share


COUNTS = ("n", "matches", "valid", "completed", "thermal_max")
TIMINGS = ("original_tps", "tps", "original_wall_ms", "wall_ms", "peak_c")


def combine(payload, totals):
    """Export checked counters only. Discard prompts, answers and worker details."""
    family = schema.family_of(payload["model"])
    variant = payload.get("variant", "original")
    groups = {(r["category"], r["lang"]): r for r in totals}
    order = [(c, lang) for c in schema.WORKLOADS for lang in schema.LANGUAGES]
    if len(totals) != len(order) or set(groups) != set(order):
        raise ValueError("Missing or duplicate workload group.")
    workloads = []
    power, low = payload["power"], payload["low_power"]
    for category, lang in order:
        g = groups[category, lang]
        if (g["family"], g["variant"]) != (family, variant):
            raise ValueError("Workload weights do not match the prose benchmark.")
        if power != g["power"]:
            power = "mixed"
        if g["low_power"]:
            low = True
        elif low is False and g["missing_low_power"]:
            low = None
        row = dict(category=category, lang=lang)
        row.update((k, g[k]) for k in COUNTS)
        row.update((k, None if g[k] is None else round(g[k], 2)) for k in TIMINGS)
        if g["missing_thermal"]:
            row["thermal_max"] = None
        workloads.append(row)
    summary = dict(payload, protocol=schema.PROTOCOL_V3, variant=variant,
                   workloads=workloads, power=power, low_power=low)
    share.encode(summary)
    return summary


def collect(folder, payload):
    # Import only for a full run. The standalone Matrix.command remains local.
    from benchmarks import summarize

    family = schema.family_of(payload["model"])
    variant = payload.get("variant", "original")
    directory = folder / "matrix"
    directory.mkdir(mode=0o700)
    print("Six workloads · 52 paired comparisons · English and Russian", flush=True)
    totals = []
    for suite in ("calls", "writing"):
        time.sleep(5)
        path = directory / f"{family}-{variant}-{suite}.json"
        summarize.matrix.run(path, family, variant, payload["hardware"], suite == "calls")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=summarize.unique)
            if raw["hardware"] != payload["hardware"]:
                raise ValueError("Workload hardware does not match the prose benchmark.")
            pairs = summarize.pairs_for(raw, family, variant, suite)
            totals.extend(summarize.summarize(pairs))
        except (TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
            raise ValueError("Invalid workload data.") from exc
        if any((g["thermal_max"] or 0) >= 2 for g in totals):
            raise RuntimeError("High thermal pressure. Allow the Mac to cool and retry.")
    return combine(payload, totals)


def display(rows):
    print("\nOriginal → Volna · decode after the first token · checks on Volna replies")
    print("Workload     lang        tok/s       ratio     exact   checks")
    for row in rows:
        n = row["n"]
        ratio = f'{row["tps"]/row["original_tps"]:.2f}×' if row["matches"] == n else "—"
        valid = "—" if row["valid"] is None else f'{row["valid"]}/{n}'
        print(f'{row["category"]:<12} {row["lang"].upper()}  '
              f'{row["original_tps"]:6.1f} → {row["tps"]:6.1f} {ratio:>8}'
              f'      {row["matches"]}/{n} {valid:>8}')
    print("No ratio for differing replies. Task checks are separate from exact agreement.")
