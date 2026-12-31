"""Allowlisted numeric reports for mobile devices and Linux CPU. No free-form text."""
import re

MOBILE = "volna-mobile-v1"
LINUX = "volna-linux-v1"
TEXT = ("prose_ru", "prose_en")
TOOLS = ("ru_truck_eta", "en_truck_eta", "ru_check_stock", "en_check_stock")
AGENT = ("single_ru_truck_eta", "single_en_check_stock", "single_ru_check_stock", "single_en_truck_eta")
SUITES = {"text": TEXT, "tools": TOOLS, "paired": TEXT + TOOLS, "agent": AGENT}


def handles(p):
    return type(p) is dict and p.get("protocol") in (MOBILE, LINUX)


def require(condition):
    if not condition:
        raise ValueError("Invalid portable benchmark")


def fields(p, keys):
    require(type(p) is dict and set(p) == set(keys.split()))


def integer(n, low, high):
    require(type(n) is int and low <= n <= high)


def timing(values, count, max_tokens, thermal=None):
    # First three values are tokens, decode microseconds, total microseconds.
    # Mobile records include the first token. Linux sums only post-first tokens.
    require(type(values) is list and len(values) == (5 if thermal is not None else 3))
    tokens, decode, elapsed = values[:3]
    integer(tokens, 2 if thermal is not None else count, max_tokens * count)
    max_us = (3_600_000_000 if thermal == 3 else 600_000_000) * count
    integer(decode, 1, max_us)
    integer(elapsed, decode + 1, max_us)
    decoded = tokens - int(thermal is not None)
    require(decoded * 1_000_000 <= decode * 50_000)
    if thermal is not None:
        for level in values[3:]:
            integer(level, -1, thermal)


def validate_mobile(p):
    fields(p, "protocol platform device os suite config reverse rows")
    ios = p["platform"] == "ios"
    require(ios or p["platform"] == "android")
    require(type(p["device"]) is str and type(p["reverse"]) is bool)
    integer(p["os"], 17 if ios else 9, 99)
    if ios:
        require(p["config"] == "metal" and p["suite"] != "agent")
        require(re.fullmatch(r"(?:iPhone|iPad)(?:[1-9][0-9]?,[1-9][0-9]?)?", p["device"]))
    else:
        require(p["config"] in ("armv8", "sdot", "armv8-packed", "sdot-packed"))
        require(re.fullmatch(r"Android|SM-[A-Z][0-9]{3}[A-Z0-9]{0,3}|Pixel (?:[4-9]a?|10)", p["device"]))
    require(type(p["suite"]) is str and p["suite"] in SUITES)
    ids = SUITES[p["suite"]]
    if p["reverse"]:
        ids = ids[::-1]
    require(type(p["rows"]) is list and len(p["rows"]) == len(ids))
    for row, task in zip(p["rows"], ids):
        agent = task in AGENT
        fields(row, "id b valid" if agent else "id a b exact valid")
        require(row["id"] == task and type(row["valid"]) is bool)
        limit = 96 if agent else (192 if task in TEXT else 320)
        if task in TEXT:
            require(row["valid"])
        timing(row["b"], 1, limit, 3 if ios else 4)
        if not agent:
            timing(row["a"], 1, limit, 3 if ios else 4)
            require(type(row["exact"]) is bool)
            require(not row["exact"] or row["a"][0] == row["b"][0])


def validate_linux(p):
    fields(p, "protocol platform device threads variant suite tree shortlist head4 vnni rows")
    require(p["protocol"] == LINUX and p["platform"] == "linux-x86_64")
    require(type(p["device"]) is str and CPU_MODEL.fullmatch(p["device"]))
    require(p["variant"] in ("original", "heretic") and p["suite"] in ("check", "lab"))
    integer(p["threads"], 1, 4096)
    require(type(p["tree"]) is int and p["tree"] in (0, 8, 15))
    require(all(type(p[k]) is bool for k in ("shortlist", "head4", "vnni")))
    sizes = ({"text": 16, "code": 16, "calls": 16, "familiar": 8} if p["suite"] == "lab"
             else {"text": 4, "code": 4, "familiar": 1})
    require(type(p["rows"]) is list and len(p["rows"]) == len(sizes))
    for row, (key, count) in zip(p["rows"], sizes.items()):
        fields(row, "id n a b")
        require(row["id"] == key and type(row["n"]) is int and row["n"] == count)
        for arm in ("a", "b"):
            timing(row[arm], count, 127 if key in ("text","code") else 319)
        require(row["a"][0] == row["b"][0])


def validate(p):
    require(handles(p))
    if p["protocol"] == MOBILE:
        validate_mobile(p)
    else:
        validate_linux(p)


CPU_MODEL = re.compile(
    r"(?:Intel(?:\(R\))? Xeon(?:\(R\))? (?:Gold |Silver |Bronze |Platinum |CPU E[357]-|w-)?"
    r"[0-9]{4,5}[A-Z]{0,2}(?: v[1-6])?"
    r"|(?:[1-9][0-9]th Gen )?Intel(?:\(R\))? Core(?:\(TM\))? (?:i[3579]-|Ultra [579] )[0-9]{3,5}(?:G[1-9]|[A-Z]{0,2})"
    r"|AMD (?:EPYC |Ryzen (?:[3579] |Threadripper )(?:PRO )?)[0-9]{2}[0-9A-Z][0-9][A-Z0-9]{0,3})"
    r"(?: [1-9][0-9]{0,2}-Core Processor|(?: CPU)? @ [0-9]\.[0-9]{2}GHz)?"
)


def rates(row, platform):
    # Never turn a mismatch, invalid action or thermally interrupted pair into a gain.
    if not row.get("valid", True) or not row.get("exact", True):
        return None
    mobile = platform != "linux-x86_64"
    severe = 2 if platform == "ios" else 3
    if mobile and any(level >= severe for key in ("a", "b") if key in row for level in row[key][3:]):
        return None
    return [(row[k][0] - int(mobile)) * 1_000_000 / row[k][1] for k in ("a","b") if k in row]
