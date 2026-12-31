"""Pair each target with its public draft for the RU/EN text benchmark."""
from argparse import Namespace
from pathlib import Path

from wide import draft_profile, heretic_chat
from . import schema


def weight_directory(family="text", weights=None):
    """Use a supplied directory exclusively, otherwise resolve each family separately."""
    if family not in schema.MODELS:
        raise ValueError("Unknown LFM3 model family.")
    if weights is not None:
        return Path(weights).expanduser().resolve()
    if (heretic_chat.ROOT / (family + ".gguf")).is_file():
        return heretic_chat.ROOT
    return heretic_chat.CACHE / "heretic"


def identity(family, variant):
    if family not in schema.MODELS or variant not in schema.VARIANTS:
        raise ValueError("Unknown LFM3 benchmark model or weight variant.")
    if (family, variant) == ("text", "original"):
        return dict(protocol=schema.PROTOCOL, model=schema.MODEL)
    return dict(protocol=schema.PROTOCOL_V2, model=schema.MODELS[family], variant=variant)


def verify_links(cache, family, variant, weights=None):
    """The installer verifies SHA-256. Reject stale links before running a different target."""
    identity(family, variant)
    stock = heretic_chat.CACHE
    root = weight_directory(family, weights)
    target = stock / heretic_chat.ORIGINAL[family] if variant == "original" else root / (family + ".gguf")
    draft = stock / heretic_chat.MODELS[family][0]
    for name, expected in (("target.gguf", target), ("draft.gguf", draft)):
        if not expected.is_file() or (cache / name).resolve(strict=True) != expected.resolve(strict=True):
            raise ValueError(f"Installed {name} does not match {family} {variant}.")


def configure(cache, mode, family="text"):
    if mode not in schema.modes(family):
        raise ValueError("Unsupported verification mode for this family.")
    tree = mode != "greedy"
    omni = family == "omni"
    tuning = {}
    if tree and omni:
        # Use the same installed DSpark-lite draft on both targets. Only the
        # environment is taken from these profiles, never their private paths.
        tuning = draft_profile.omni_text_profile(cache, mode)["env"]
    elif tree:
        profile = draft_profile.flow_profile if mode == "flow" else draft_profile.fast_profile
        tuning = dict(profile(cache)["env"], VOLNA_DRAFT_IDS=str(cache / "24576.ids"))
    return Namespace(engine=cache / ("omni-engine" if omni else "engine"), model=cache / "target.gguf",
                     context=4096, threads=4, ubatch=512, draft=cache / "draft.gguf" if tree else None,
                     family=family, native=tree and not omni, adaptive=tree and omni, tree=tree,
                     spark_mix=int(tuning.get("VOLNA_SPARK_MIX", 0)), draft_policy=mode, tuning=tuning)
