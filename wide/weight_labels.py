"""Identify the target GGUF in local CPU and media reports."""
from hashlib import sha256
import json
from pathlib import Path
import re

MANIFEST = Path(__file__).resolve().parents[1] / "macbench" / "variants.json"
LABELS = {"original": "Stock weights", "heretic": "Heretic weights", "custom": "Custom weights"}


def fingerprint(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identify(family, digest, expected=None):
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid target model hash")
    specs = json.loads(MANIFEST.read_bytes())[family]
    variant = {specs["source"]: "original", specs["target"]: "heretic"}.get(digest, "custom")
    if expected is not None and expected != variant:
        raise ValueError("Target model hash does not match the requested weight variant")
    return variant


def card_label(report, family):
    # Old CPU reports had no model hash. Do not assume they used stock weights.
    digest = report.get("sha256", {}).get("model")
    if digest is None and "variant" not in report:
        return "Weights unspecified"
    return LABELS[identify(family, digest, report.get("variant"))]
