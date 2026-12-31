"""Local RU/EN benchmarks use each family's own target, draft and Metal evidence."""
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macbench import measure, profiles, schema, share
from wide import draft_profile, heretic_chat, m4


class ProfilesTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        self.fixture = json.loads((ROOT / "diagnostics/macbench/m4-max-standard/details.json").read_text())

    def test_installation_matches_variant_and_draft(self):
        bundle = self.cache / "weights"
        bundle.mkdir()
        stock = self.cache / "original"
        stock.mkdir()
        with patch.object(heretic_chat, "CACHE", stock):
            for family in schema.MODELS:
                base = stock / heretic_chat.ORIGINAL[family]
                local = bundle / (family + ".gguf")
                draft = stock / heretic_chat.MODELS[family][0]
                for file in (base, local, draft):
                    file.touch()
                with self.subTest(family=family):
                    target = self.cache / "target.gguf"
                    helper = self.cache / "draft.gguf"
                    target.symlink_to(base)
                    helper.symlink_to(draft)
                    profiles.verify_links(self.cache, family, "original")
                    with self.assertRaises(ValueError):
                        profiles.verify_links(self.cache, family, "heretic", bundle)
                    target.unlink()
                    target.symlink_to(local)
                    profiles.verify_links(self.cache, family, "heretic", bundle)
                    helper.unlink()
                    helper.symlink_to(base)
                    with self.assertRaises(ValueError):
                        profiles.verify_links(self.cache, family, "heretic", bundle)
                    target.unlink()
                    helper.unlink()

    def test_engine_and_draft_pairing(self):
        for family in schema.MODELS:
            for mode in schema.modes(family):
                cfg = measure.configure(self.cache, mode, family)
                self.assertEqual(cfg.model, self.cache / "target.gguf")
                self.assertEqual(cfg.engine.name, "omni-engine" if family == "omni" else "engine")
                self.assertFalse(getattr(cfg, "mmproj", None))
                if mode == "greedy":
                    self.assertFalse(cfg.tree)
                    self.assertIsNone(cfg.draft)
                    self.assertEqual(cfg.tuning, {})
                    continue
                self.assertEqual(cfg.draft, self.cache / "draft.gguf")
                if family == "omni":
                    self.assertTrue(cfg.adaptive)
                    self.assertNotIn("VOLNA_PIPE", cfg.tuning)
                    self.assertNotIn("VOLNA_DRAFT_IDS", cfg.tuning)
                    self.assertNotIn("VOLNA_SPARK_COPY", cfg.tuning)
                    self.assertEqual(cfg.tuning["VOLNA_CLOSE"], "1")
                    self.assertEqual(cfg.tuning["VOLNA_RECHECK"], "1")
                    self.assertEqual(cfg.spark_mix, 2 if mode == "spark" else 0)
                else:
                    self.assertTrue(cfg.native)
                    self.assertEqual(cfg.tuning["VOLNA_DRAFT_IDS"], str(self.cache / "24576.ids"))
                    self.assertEqual(cfg.tuning.get("VOLNA_PIPE"), "3" if mode == "flow" else None)
        for family, mode in (("text","spark"),("vl","fusion"),("omni","flow")):
            with self.assertRaises(ValueError):
                measure.configure(self.cache, mode, family)

    def test_separate_checks_for_media_and_omni_text(self):
        for profile in (draft_profile.spark_profile(self.cache),
                        draft_profile.fusion_profile(self.cache, "omni")):
            self.assertNotIn("VOLNA_CLOSE", profile["env"])
            self.assertNotIn("VOLNA_RECHECK", profile["env"])
        for mode in ("spark", "fusion"):
            cfg = profiles.configure(self.cache, mode, "omni")
            self.assertEqual(cfg.tuning["VOLNA_CLOSE"], "1")
            self.assertEqual(cfg.tuning["VOLNA_RECHECK"], "1")

    def test_matching_tokens_temperature_and_model_identity(self):
        # Replay only local aggregate fixtures. No models are loaded or sent.
        hw = self.fixture["summary"]["hardware"]
        for family in schema.MODELS:
            modes = schema.modes(family)
            for variant in schema.VARIANTS:
                with self.subTest(family=family, variant=variant):
                    blocks = deepcopy(self.fixture["blocks"])
                    for b, mode in zip(blocks, modes + modes[::-1]):
                        b.update(family=family, variant=variant, mode=mode)
                        if family == "omni" and mode != "greedy":
                            b["rows"][0]["close"] = dict(checks=1, changes=1, batches=7, vectors=110, ms=300)
                    with patch.object(profiles, "verify_links") as verify, \
                         patch.object(measure.machine, "hardware", return_value=hw), \
                         patch.object(measure, "block", side_effect=blocks), redirect_stdout(io.StringIO()):
                        p, series, _ = measure.run(self.cache, "standard", family=family, variant=variant)
                    verify.assert_called_once_with(self.cache, family, variant, None)
                    share.encode(p)
                    self.assertNotIn('"close"', json.dumps(p))
                    self.assertEqual(p["model"], schema.MODELS[family])
                    self.assertEqual(tuple(r["mode"] for r in p["runs"]), modes)
                    self.assertEqual(p.get("variant", "original"), variant)
                    if (family, variant) == ("text", "original"):
                        self.assertEqual(p, self.fixture["summary"])
                    else:
                        self.assertEqual(p["protocol"], schema.PROTOCOL_V2)
                        self.assertIn("variant", p)
                    for row in p["runs"]:
                        self.assertEqual(row["matches"], 24)
                        self.assertEqual(row["temp_peak_c"], max(t for batch in series[row["mode"]]
                                                                 for t in batch if t is not None))
                    blocks[1]["rows"][0]["signature"] = "0"*64
                    mismatch, _ = measure.summarize(hw, "standard", blocks, family=family, variant=variant)
                    self.assertEqual(mismatch["runs"][1]["matches"], 23)
                    with self.assertRaises(ValueError):
                        share.encode(mismatch)
                    blocks[0]["variant"] = "original" if variant == "heretic" else "heretic"
                    with self.assertRaisesRegex(ValueError, "different models"):
                        measure.summarize(hw, "standard", blocks, family=family, variant=variant)

    def test_omni_requires_dspark_and_actual_kernel_widths(self):
        markers = [
            "VOLNA_GPU Apple M4 Max", "ggml_metal", "offloaded 25/25 layers to GPU",
            "offloaded 5/5 layers to GPU", "VOLNA_DFLASH ready device", "VOLNA_DSPARK ready",
            "VOLNA_SPARK compact", "VOLNA_SPARK guard", "VOLNA_DRAFT_DEPTH 5",
            "VOLNA_ADAPT active 1.26", "VOLNA_CLOSE active", "VOLNA_RECHECK active width=16",
            "VOLNA_METAL active tree8", "VOLNA_METAL active tree15",
        ]
        def inspect(lines):
            with TemporaryFile() as log:
                log.write("\n".join(lines).encode())
                log.flush()
                return measure.metal_proof(log, cfg, "Apple M4 Max", {"tree8", "tree15"})
        for mode in ("fusion", "spark"):
            cfg = measure.configure(self.cache, mode, "omni")
            lines = markers + (["VOLNA_SPARK_MIX active 2"] if mode == "spark" else [])
            self.assertTrue(inspect(lines)["gpu_verified"])
            for marker in lines:
                with self.subTest(mode=mode, marker=marker), self.assertRaises(RuntimeError):
                    inspect([s for s in lines if s != marker])

    def test_omni_prefix_replay_counters_and_dispatch(self):
        counters = dict(checks=1, changes=1, batches=7, vectors=110, ms=348.2)
        row = dict(tokens=list(range(192)), total_ms=1400)
        with TemporaryFile() as log:
            for invalid in (None, {}, dict(counters, changes=2), dict(counters, vectors=113),
                            dict(counters, batches=True), dict(counters, ms=float("nan"))):
                with self.subTest(stats=invalid), self.assertRaises(ValueError):
                    measure.check_replay(dict(row, close=invalid), log)
            measure.check_replay(dict(row, close=dict(checks=0, changes=0, batches=0,
                                                      vectors=0, ms=0)), log)
            with self.assertRaises(RuntimeError):
                measure.check_replay(dict(row, close=counters), log)
            log.write(b"VOLNA_RECHECK vectors\n")
            log.flush()
            measure.check_replay(dict(row, close=counters), log)

    def test_omni_block_retains_local_replay_evidence(self):
        counters = dict(checks=0, changes=0, batches=0, vectors=0, ms=0)
        def worker(cfg, log):
            def generate(*args, **kwargs):
                step = dict(source="tree", width=8, emitted=1, accepted=0, elapsed_ms=4,
                            parents=[-1]+[0]*7, path=[0])
                return dict(tree=True, mode="text", stop="eos", tokens=[12, m4.EOS],
                            prompt_ids=[1], replays=0, ttft_ms=2, total_ms=6, wall_ms=7,
                            adaptive_cost=1.26, draft_width=8, spark_guard=True, spark_mix=2,
                            spark_coverage="11", passes=[step], close=dict(counters, extra=1))
            return nullcontext(generate)
        with patch.object(measure.app, "worker", worker), \
             patch.object(measure.machine, "Counters"), \
             patch.object(measure.machine, "supply", return_value="ac"), \
             patch.object(measure.machine, "sample", return_value=dict(thermal=0)), \
             patch.object(heretic_chat, "check_kernels"), patch.object(measure, "metal_proof"), \
             patch.object(measure, "check_replay", wraps=measure.check_replay) as check:
            block = measure.block(self.cache, "Apple M4 Max", "spark", [("en", 2, "test")],
                                  "quick", family="omni", variant="heretic")
        check.assert_called_once()
        self.assertEqual(block["rows"][0]["close"], counters)

    def test_schedule_uses_family_text_format_and_same_cases(self):
        for family in schema.MODELS:
            quick = list(measure.schedule("quick", family))
            self.assertEqual([mode for mode, _ in quick], list(schema.modes(family)))
            for _, cases in quick:
                self.assertEqual([(lang, i) for lang, i, _ in cases],
                                 [("ru",0),("en",0),("ru",1),("en",1)])
                self.assertEqual(all("Respond in text." in prompt for _, _, prompt in cases),
                                 family == "omni")
            full = list(measure.schedule("standard", family))
            self.assertEqual(full[0][1][::-1], full[-1][1])
