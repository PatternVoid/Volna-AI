"""Local draft options shared by the Metal benchmark and the chat launcher."""
from pathlib import Path


NATIVE_ADAPTIVE = False
NATIVE_FLAGS = ("VOLNA_ORDERED", "VOLNA_PREDICT_CACHE", "VOLNA_NATIVE_HEAD", "VOLNA_STREAM", "VOLNA_CLOSE")
MATRIX_FLAGS = ("VOLNA_DOWN","VOLNA_STRIPE")
FAST_FLAGS = ("VOLNA_RECHECK",)
CORE_FLAGS = ("VOLNA_SOLO", "VOLNA_CORE_STREAM", "VOLNA_CORE_FFN")
FLOW3_FLAGS = ("VOLNA_PASS3", "VOLNA_ARBOR", "VOLNA_OVERLAP")


def fusion_profile(root, family, *, original=False):
    """Keep the measurements independent of local legacy calibration choices."""
    if family not in ("text", "vl", "omni"):
        raise ValueError("Неизвестное семейство черновика.")
    env = dict(VOLNA_FUSE="1", VOLNA_CONV_FUSE="1", VOLNA_SHARED="1",
               VOLNA_ADAPT="1", VOLNA_ADAPT_COST="1.26")
    config = dict(engine=root/"fusion"/"volna-wide", env=env)
    if family == "omni":
        if not original:
            config["draft"] = root/"drafts"/"omni.gguf"
        env.update(VOLNA_SPARK_COMPACT="1", VOLNA_SPARK_GUARD="1", VOLNA_SHAPE_FAST="1",
                   VOLNA_SHAPE_TEMP="1.15", VOLNA_DRAFT_DEPTH="5")
    else:
        env.update(VOLNA_DRAFT_FUSE="1", VOLNA_SELECTOR="1")
    return config


def compact_profile(root):
    config = fusion_profile(root, "text")
    config["vocab"] = root/"drafts"/"24576.ids"
    config["env"]["VOLNA_DRAFT_LIMIT"] = "24576"
    return config


def spark_profile(root):
    """Omni Heretic. Consult the draft vocabulary before resuming speculation."""
    config = fusion_profile(root, "omni")
    config["engine"] = root/"spark"/"volna-wide"
    config["env"].update(VOLNA_ORDERED="1", VOLNA_PREDICT_CACHE="1", VOLNA_SOLO="1",
                         VOLNA_NATIVE_HEAD="1", VOLNA_DOWN="1", VOLNA_STRIPE="1",
                         VOLNA_SPARK_MIX="2", VOLNA_BATCH="1")
    return config


def omni_text_profile(root, mode):
    """Public DSpark weights, text-only replay. Do not attach a media projector."""
    if mode not in ("spark", "fusion"):
        raise ValueError("Unknown Omni text profile")
    profile = spark_profile(root) if mode == "spark" else fusion_profile(root, "omni", original=True)
    env = dict(profile["env"], VOLNA_CLOSE="1", VOLNA_RECHECK="1")
    return dict(engine=root/"core"/"volna-wide", env=env)


def native_profile(root, *, stock=False):
    """Heretic 1.7B, identical Metal executor and shortlist for both drafts."""
    config = compact_profile(root)
    config["engine"] = root/"native"/"volna-wide"
    if not stock:
        config["draft"] = root/"native"/"text.gguf"
    env = config["env"]
    env.update(dict.fromkeys(NATIVE_FLAGS, "1"))
    if not NATIVE_ADAPTIVE:
        del env["VOLNA_ADAPT"], env["VOLNA_ADAPT_COST"]
    return config


def matrix_profile(root):
    """Paired Q4_0 projection loads with the unmodified DFlash2 draft."""
    config = native_profile(root, stock=True)
    config["engine"] = root/"matrix"/"volna-wide"
    config["env"].update(dict.fromkeys(MATRIX_FLAGS,"1"))
    return config


def fast_profile(root):
    """Run independent prefix checks in groups with single-token projection order."""
    config = matrix_profile(root)
    config["engine"] = root/"fast"/"volna-wide"
    config["env"].update(dict.fromkeys(FAST_FLAGS, "1"))
    return config


def flow_profile(root):
    """Text-only Metal verifier and concurrent feature projection for stock DFlash2."""
    config = fast_profile(root)
    config["engine"] = root/"flow"/"volna-wide"
    config["env"].update(VOLNA_PIPE="3", VOLNA_BODY="1", VOLNA_WINDOW="1")
    return config


def flow3_profile(root):
    """Opt-in tree allocation, provisional draft launch and paired FFN kernels."""
    config = flow_profile(root)
    config["engine"] = root/"flow3"/"volna-wide"
    config["env"].update(dict.fromkeys(FLOW3_FLAGS, "1"))
    return config


def stride_profile(root):
    """Experimental per-answer ranking and short matches in the same eight slots."""
    config = fast_profile(root)
    config["engine"] = root/"stride"/"volna-wide"
    config["env"].update(VOLNA_BRANCH="1", VOLNA_HYBRID="2", VOLNA_SHAPE_TEMP="1.35")
    return config


def profile(folder, family, params, *, original_draft=None):
    if family not in ("text", "vl", "omni"):
        raise ValueError("Неизвестное семейство черновика.")
    root = Path(folder).resolve()
    draft = Path(original_draft) if original_draft else root/(family+".gguf")
    if not draft.is_file():
        raise FileNotFoundError(draft)
    depth, temp = params["depth"], params["temp"]
    if (type(depth) is not int or not 3 <= depth <= (5 if family=="omni" else 8)
            or type(temp) not in (float, int) or not 0.1 <= temp <= 4):
        raise ValueError("Неверная конфигурация черновика.")
    env = dict(VOLNA_SHAPE_FAST="1", VOLNA_DRAFT_DEPTH=str(depth), VOLNA_SHAPE_TEMP=str(temp))
    if params.get("top16") is True:
        env["VOLNA_TOP16"]="1"
    if family=="omni":
        env["VOLNA_SPARK_COMPACT"]="1"
        if params.get("guard") is True:
            env["VOLNA_SPARK_GUARD"]="1"
    else:
        n = params["limit"]
        if type(n) is not int or not 4096 <= n <= 48000:
            raise ValueError("Неверное ограничение словаря черновика.")
        env["VOLNA_DRAFT_LIMIT"]=str(n)
        if n!=48000:
            env["VOLNA_DRAFT_IDS"]=str(root/(str(n)+".ids"))
    return dict(draft=str(draft), env=env)
