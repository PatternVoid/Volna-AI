"""Bounded, input-only guesses for Liquid models. Every token needs model verification."""
from itertools import permutations
import json
import keyword
import re


_NAME = re.compile(r"[\w][\w.-]{0,47}")
_VALUE = re.compile(r"[\w][\w.-]{0,23}")
_LIMITED = re.compile(
    r"\b(?:не|кроме|пропусти|только|нет|skip|except|never|only|not|don['’]t|without)\b",
    re.IGNORECASE,
)


def _table(text, fields):
    """Return dictionaries keyed by input labels and the prose preceding them."""
    if "[" in text:
        start = text.index("[")
        rows = json.loads(text[start:])
        if isinstance(rows, list) and all(isinstance(r, dict) and r.keys() == fields.keys() for r in rows):
            return rows, ""
        return [], ""

    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "," not in line:
            continue
        names = [cell.strip() for cell in line.split(",")]
        if len(names) == len(fields) and set(names) == fields.keys():
            rows = [[cell.strip() for cell in line.split(",")] for line in lines[i + 1:]]
            if all(len(row) == len(names) for row in rows):
                return [dict(zip(names, row)) for row in rows], ""
            return [], ""

    # In natural language, look for repeated groups of labelled identifiers.
    # Do not treat arbitrary prose words as values.
    width = len(fields)
    rows, row, previous, intro = [], {}, None, ""
    for word in re.finditer(r"[\w.-]+", text):
        value = word.group().rstrip(".")
        if previous and _VALUE.fullmatch(value) and any(c.isalpha() for c in value) and (
                any(c.isdigit() for c in value) or value.isupper() and len(value) > 1):
            label = previous.group().casefold()
            gap = text[previous.end():word.start()].strip()
            if gap not in ("", ":", "=") or not _NAME.fullmatch(label) or label in row:
                return [], ""
            if not rows and not row:
                intro = text[:previous.start()].casefold()
            row[label] = value
            if len(row) == width:
                if rows and row.keys() != rows[0].keys():
                    return [], ""
                rows.append(row)
                row = {}
        previous = word
    return ([], "") if row else (rows, intro)


def predict(prompt: str, *, style="xml") -> list[str]:
    """Guess XML (LFM3) or Python-style (LFM2.5) calls without an EOS token."""
    if style not in ("xml", "python"):
        raise ValueError("Неизвестный формат вызова функции.")
    if not isinstance(prompt, str) or len(prompt) > 65536 or prompt.count("<tools>") != 1:
        return []
    history, role, tail = prompt.rpartition("<|im_start|>user\n")
    _, opening, schema = history.partition("<tools>")
    schema, closing, _ = schema.partition("</tools>")
    text, end, _ = tail.partition("<|im_end|>")
    if not (role and opening and closing and end) or len(schema) > 8192 or len(text) > 8192:
        return []
    if _LIMITED.search(text):
        return []
    try:
        tool = json.loads(schema)
        if isinstance(tool, list) and len(tool) == 1:
            tool = tool[0]
        if isinstance(tool, dict) and tool.get("type") == "function":
            tool = tool["function"]
        name, params = tool["name"], tool["parameters"]
        fields, required = params["properties"], params["required"]
        if (not _NAME.fullmatch(name) or params["type"] != "object" or not isinstance(fields, dict)
                or not 1 <= len(fields) <= 3 or not isinstance(required, list)
                or len(required) != len(fields) or set(required) != fields.keys()
                or any(not _NAME.fullmatch(k) or v["type"] != "string" for k, v in fields.items())):
            return []
        rows, intro = _table(text.strip(), fields)
    except (KeyError, TypeError, ValueError, RecursionError):
        return []
    if not 2 <= len(rows) <= 32 or any(not isinstance(v, str) or not _VALUE.fullmatch(v)
                                      for row in rows for v in row.values()):
        return []
    if style == "python" and any(not k.isidentifier() or keyword.iskeyword(k) for k in (name, *fields)):
        return []

    # Prefer exact column names. An introductory sentence may mention translated
    # labels in schema order even when the data itself lists them differently.
    labels = list(rows[0])
    if intro and all(label in intro for label in labels):
        labels.sort(key=intro.index)
    candidates = []
    for order in permutations(labels):
        if any(k.casefold() in labels and k.casefold() != label for k, label in zip(fields, order)):
            continue
        calls = []
        for row in rows:
            if style == "python":
                args = ", ".join(f"{key}={row[label]!r}" for key, label in zip(fields, order))
                calls.append(f"{name}({args})")
            else:
                args = "".join(f"<parameter={key}>\n{row[label]}\n</parameter>\n"
                               for key, label in zip(fields, order))
                calls.append(f"<tool_call>\n<function={name}>\n{args}</function>\n</tool_call>")
        if style == "python":
            answer = "<|tool_call_start|>[" + ", ".join(calls) + "]<|tool_call_end|>"
        else:
            answer = "\n\n".join(calls)
        if answer not in candidates:
            candidates.append(answer)
    return candidates
