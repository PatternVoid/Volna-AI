"""Offline checks for weight selection, command guidance and benchmark labels."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import matrix
from macbench import cli, profiles
from public_cli import chat, tools
from wide import cpu_card, heretic_chat, media_bench, weight_labels


class Selection(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.local = self.root / "models/heretic"
        self.local.mkdir(parents=True)
        self.cache = self.root / "cache"
        self.cached = self.cache / "heretic"
        self.cached.mkdir(parents=True)
        for owner, attr, value in ((heretic_chat, "ROOT", self.local), (heretic_chat, "CACHE", self.cache),
                                   (matrix, "CACHE", self.cache), (chat, "CACHE", self.cache)):
            mock = patch.object(owner, attr, value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_partial_directory_and_explicit_override(self):
        self.assertEqual(profiles.weight_directory("text"), self.cached)
        (self.local/"text.gguf").touch()
        (self.cached/"vl.gguf").touch()
        self.assertEqual(profiles.weight_directory("text"), self.local)
        self.assertEqual(profiles.weight_directory("vl"), self.cached)
        self.assertEqual(profiles.weight_directory("omni"), self.cached)
        self.assertEqual(profiles.weight_directory("vl", self.local), self.local.resolve())
        self.assertEqual([f for f,v in cli.plan(cli.options([])) if v == "heretic"], ["text", "vl"])
        plan = cli.plan(cli.options(["--weights", str(self.local)]))
        self.assertEqual([f for f,v in plan if v == "heretic"], ["text"])
        self.assertEqual(len(cli.plan(cli.options(["--variant", "both"]))), 6)

    def test_chat_uses_the_correct_target_and_draft(self):
        (self.local/"text.gguf").touch()
        target = self.cached/"vl.gguf"
        draft = self.cache/heretic_chat.MODELS["vl"][0]
        target.touch()
        draft.touch()
        (self.cache/"target.gguf").symlink_to(target)
        (self.cache/"draft.gguf").symlink_to(draft)
        args = chat.options(["--family", "vl", "--heretic"])
        with patch.object(chat.subprocess, "run") as installer:
            cfg = chat.install(args)
            self.assertEqual(installer.call_args.args[0][-1], self.cached)
        self.assertEqual(cfg.model, target.resolve())
        self.assertEqual(cfg.draft, draft.resolve())
        with self.assertRaises(ValueError):
            profiles.verify_links(self.cache, "text", "heretic")

    def test_matrix_resolves_each_variant_and_guidance_runs(self):
        (self.local/"text.gguf").touch()
        err = StringIO()
        with patch.object(sys, "argv", ["tools.py", "--benchmark", "--heretic"]), \
                redirect_stderr(err), self.assertRaises(SystemExit):
            tools.main()
        suggestion = shlex.split(err.getvalue().split("/bin/bash Matrix.command ")[-1])
        self.assertIn("--output", suggestion)
        suggestion[suggestion.index("--output")+1] = str(self.root/"tool-results")
        for flags, expected in ((suggestion, [self.local]),
                                (["--heretic", "--suite", "calls", "--output", str(self.root/"all")],
                                 [self.local, self.cached, self.cached])):
            with patch.object(matrix.sys, "argv", ["matrix.py"]+flags), patch.object(matrix.os, "umask"), \
                    patch.object(matrix.machine, "hardware"), patch.object(matrix.subprocess, "run") as install, \
                    patch.object(matrix.profiles, "verify_links") as verify, patch.object(matrix, "run"), \
                    patch.object(matrix.time, "sleep"):
                matrix.main()
            self.assertEqual([c.args[0][-1] for c in install.call_args_list if c.args[0][4] == "heretic"],
                             expected)
            self.assertEqual([c.args[-1] for c in verify.call_args_list if c.args[2] == "heretic"], expected)


def cpu_fixture():
    cpu = dict(model="Intel Xeon Gold 5412U", threads=16, system="Linux", machine="x86_64")
    counts = dict(text=4, code=4, familiar=1)
    result = dict(cpu=cpu, threads=16, draft_width=8, status="complete", backend="cpu", mode_verified=True,
                  timing_diagnostic=False, diagnostic=False, action="check", head4="0", shortlist=False,
                  roles=["greedy", "tree"], summary={group: {} for group in counts}, runs=[])
    for role in result["roles"]:
        rows = []
        for group, n in counts.items():
            tool = group == "familiar"
            tree = role == "tree" and not tool
            source, width = ("greedy", 1) if role == "greedy" else ("tree", 8) if tree else ("schema", 80)
            for i in range(n):
                rows.append(dict(group=group, id=f"{group}{i}", mode="tools" if tool else group,
                                 tree=tree, draft_width=8 if tree else 0, replays=0, role=role, rep=0,
                                 tokens=[1, 124900], prompt_ids=[2], cap=320 if tool else 128, stop="eos",
                                 ttft_ms=10, total_ms=20, passes=[dict(source=source, width=width, emitted=1)]))
            result["summary"][group][role] = dict(timing_diagnostic=False, differences=[], match_greedy=n,
                                                  requests=n, decode_tps=100, mean_total_ms=20)
        result["runs"].append(dict(rep=0, role=role, rows=rows, mode_verified=True, gpu=None, gpu_layers=0,
                                   metal_log=False, dflash=role=="tree", shortlist_verified=False,
                                   head4_verified=False))
    return result


class Labels(unittest.TestCase):
    def test_cpu_and_media_variants(self):
        specs = json.loads(weight_labels.MANIFEST.read_bytes())
        for family, spec in specs.items():
            for variant, field, label in (("original", "source", "Stock weights"),
                                          ("heretic", "target", "Heretic weights")):
                with self.subTest(family=family, variant=variant):
                    if family == "text":
                        report, render = cpu_fixture(), cpu_card.render
                        self.assertIn("Weights unspecified", render(report))
                    else:
                        row = dict(requests=1, match_greedy=1, verified=True, speedup=dict(decode=1.0),
                                   decode_tps=100, median_ttft_ms=10, mean_total_ms=20)
                        report = dict(status="complete", family=family, runs=[dict(gpu="Apple M4")],
                                      rounds=1, cases=[1], cap=96, warm_media=False, tree_cost_ratio=1.34,
                                      summary=dict(image=dict.fromkeys(media_bench.WIDTHS, row)))
                        render = media_bench.markdown_card
                    report["sha256"] = dict(model=spec[field])
                    self.assertIn(label, render(report))
                    report["variant"] = variant
                    self.assertIn(label, render(report))
                    self.assertIn("| Original |", render(report))
                    report["variant"] = "heretic" if variant == "original" else "original"
                    with self.assertRaises(ValueError):
                        render(report)

    def test_unknown_model_cannot_claim_a_verified_label(self):
        self.assertEqual(weight_labels.identify("text", "0"*64), "custom")
        for digest in (None, "invalid", "0"*64):
            with self.assertRaises(ValueError):
                weight_labels.identify("omni", digest, "heretic")


if __name__ == "__main__":
    unittest.main()
