"""Check cross-field invariants of macbench.measure after schema.validate.

These checks catch inconsistent claims. They cannot authenticate a Mac or its
measurements. No chip-specific performance or relative speed assumptions.
"""

# Rates, energy, power and times are rounded to two decimals independently.
HALF = .005000001


def _fits(row, ru, en):
    """The total decode time is the sum of the two language decode times."""
    r, e, t = row["ru_tps"], row["en_tps"], row["tps"]
    return (ru/(r+HALF) + en/(e+HALF) <= (ru+en)/(t-HALF)
            and ru/(r-HALF) + en/(e-HALF) >= (ru+en)/(t+HALF))


def check(payload):
    rows = payload["runs"]
    rounds = 2 if payload["suite"] == "standard" else 1
    responses, tokens = rows[0]["responses"], rows[0]["tokens"]
    decoded = tokens - responses  # Each first token belongs to prefill.
    if decoded < responses or decoded % rounds:
        raise ValueError("Inconsistent repeated token counts")

    for row in rows:
        if any(type(v) is float and v != round(v, 2) for v in row.values()):
            raise ValueError("Unexpected metric precision")
        # wall_ms includes prefill, decode and nonnegative IPC overhead.
        decode_ms = 1000 * decoded / (row["tps"] + HALF)
        if (row["wall_ms"] - row["ttft_ms"] + 2*HALF) * responses < decode_ms:
            raise ValueError("Decode time exceeds wall time")

        watts, joules = row["gpu_watts"], row["joules_1k"]
        if (watts is None) != (joules is None):
            raise ValueError("Incomplete GPU energy measurement")
        if watts is not None:
            # Counters include inter-response work. machine.Counters allows
            # up to 50 ms of counter/clock disagreement per block.
            min_ms = (row["wall_ms"] - HALF) * responses - 50 * rounds
            if (watts-HALF)*min_ms > (joules+HALF)*tokens:
                raise ValueError("Energy interval shorter than timed work")

        peak = row["temp_peak_c"]
        for temp in (peak, row["temp_start_c"], row["temp_end_c"]):
            if temp is not None and (peak is None or not 12 <= temp <= peak < 125):
                raise ValueError("Inconsistent sensor readings")
        if row["thermal_max"] not in (None, 0, 1):
            raise ValueError("Thermal state would abort this protocol")

    # Each language has half of the responses, with 1..191 decode tokens
    # each. Exact repeats mean both language counts are multiples of rounds.
    # With EOS, the split is unknown but must be identical in all modes.
    low = max(responses//2, decoded - 191*(responses//2))
    high = decoded - low
    if not any(all(_fits(row, ru, decoded-ru) for row in rows)
               for ru in range(low, high+1, rounds)):
        raise ValueError("Inconsistent language throughput")
