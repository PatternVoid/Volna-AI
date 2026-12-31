"""Allowlist for Volna's public Mac benchmark. No free-form strings."""
import json
import math
import re


PROTOCOL = "volna-mac-v1"
PROTOCOL_V2 = "volna-mac-v2"
MODEL = "LFM3-1.7B-QAD-Q4_0"
MODELS = {"text": MODEL, "vl": "LFM3-VL-2B-QAD-Q4_0", "omni": "LFM3-Omni-2B-Q4_0"}
VARIANTS = ("original", "heretic")
MODES = ("greedy", "fast", "flow")
OMNI_MODES = ("greedy", "fusion", "spark")
MODE_LABELS = {"greedy": "Original", "fast": "Fast", "flow": "Flow", "fusion": "Fusion", "spark": "Spark"}
SUITES = {"quick": 4, "standard": 24}
DEVICES = ("MacBook Air", "MacBook Pro", "Mac mini", "Mac Studio", "Mac Pro", "iMac", "Mac")
CHIP = re.compile(r"Apple M[1-9](?: (?:Pro|Max|Ultra|Fusion|Extreme))?")
FIELDS = {"protocol", "model", "suite", "hardware", "power", "low_power", "runs"}
HARDWARE = {"chip", "device", "ram_gb", "gpu_cores", "macos"}
RUN = {"mode", "responses", "matches", "tokens", "tps", "ru_tps", "en_tps", "ttft_ms",
       "wall_ms", "temp_start_c", "temp_end_c", "temp_peak_c", "gpu_watts", "joules_1k",
       "gpu_top_pct", "thermal_max"}


def modes(family):
    if family not in MODELS:
        raise ValueError("Unknown model family")
    return OMNI_MODES if family == "omni" else MODES


def family_of(model):
    for family, name in MODELS.items():
        if model == name:
            return family
    raise ValueError("Unknown model")


def canonical(payload):
    """Encode a validated report, normalizing integral metrics including negative zero."""
    rows = [{k: int(v) if type(v) is float and v.is_integer() else v
             for k, v in row.items()} for row in payload["runs"]]
    return json.dumps(dict(payload, runs=rows), sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii")


def _require(condition, field):
    # Static field names only. Do not echo any unexpected data in a response.
    if not condition:
        raise ValueError("Invalid " + field)


def _exact(obj, fields, name):
    _require(type(obj) is dict and obj.keys() == fields, name + " fields")


def _bounded(obj, key, low, high, *, integer=False, nullable=False):
    value = obj[key]
    if nullable and value is None:
        return
    valid = type(value) is int or (not integer and type(value) is float and math.isfinite(value))
    _require(valid and low <= value <= high, key)


def validate(payload):
    """Validate the full wire object on both sides, or raise ValueError."""
    if type(payload) is dict and payload.get("protocol") == PROTOCOL_V2:
        _exact(payload, FIELDS | {"variant"}, "submission")
        _require(payload["variant"] in VARIANTS, "weight variant")
        family = family_of(payload["model"])
    else:
        _exact(payload, FIELDS, "submission")
        _require(payload["protocol"] == PROTOCOL and payload["model"] == MODEL, "protocol or model")
        family = "text"
    suite = payload["suite"]
    _require(type(suite) is str and suite in SUITES, "suite")
    _require(payload["power"] in ("ac", "battery", "mixed", "unknown"), "power")
    _require(type(payload["low_power"]) is bool or payload["low_power"] is None, "low_power")
    hw = payload["hardware"]
    _exact(hw, HARDWARE, "hardware")
    _require(type(hw["chip"]) is str and CHIP.fullmatch(hw["chip"]), "chip")
    _require(hw["device"] in DEVICES, "device")
    _bounded(hw, "ram_gb", 1, 4096, integer=True)
    _bounded(hw, "gpu_cores", 1, 1024, integer=True, nullable=True)
    _bounded(hw, "macos", 11, 99, integer=True)

    rows = payload["runs"]
    expected = modes(family)
    _require(type(rows) is list and len(rows) == len(expected), "runs")
    count = SUITES[suite]
    for row, mode in zip(rows, expected):
        _exact(row, RUN, "run")
        _require(row["mode"] == mode, "mode or order")
        _bounded(row, "responses", count, count, integer=True)
        _bounded(row, "matches", count, count, integer=True)
        _bounded(row, "tokens", count + 1, count * 192, integer=True)
        _require(row["tokens"] == rows[0]["tokens"], "token comparison")
        for key in ("tps", "ru_tps", "en_tps"):
            _bounded(row, key, .001, 100000)
        _bounded(row, "ttft_ms", 0, 3600000)
        _bounded(row, "wall_ms", row["ttft_ms"], 3600000)
        _require(row["wall_ms"] > 0, "wall_ms")
        for key in ("temp_start_c", "temp_end_c", "temp_peak_c"):
            _bounded(row, key, 0, 140, nullable=True)
        _bounded(row, "gpu_watts", 0, 2000, nullable=True)
        _bounded(row, "joules_1k", 0, 1e8, nullable=True)
        _bounded(row, "gpu_top_pct", 0, 100, nullable=True)
        _bounded(row, "thermal_max", 0, 3, integer=True, nullable=True)
