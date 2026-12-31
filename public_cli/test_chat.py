"""CPU-only checks. No models, downloads, subprocesses or GPU needed."""
import fcntl
import os
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from public_cli import chat


class PublicChat(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root/"macbench"
        self.cache.mkdir()
        for family in chat.schema.MODELS:
            for name in (chat.heretic_chat.ORIGINAL[family], chat.heretic_chat.MODELS[family][0]):
                (self.root/name).touch()
        for target, attr, value in ((chat, "CACHE", self.cache), (chat.heretic_chat, "CACHE", self.root)):
            ctx = patch.object(target, attr, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        installer = patch.object(chat.subprocess, "run", side_effect=self.install)
        self.run_mock = installer.start()
        self.addCleanup(installer.stop)

    def install(self, cmd, **kwargs):
        self.assertEqual(cmd, ["/bin/bash", chat.ROOT/"macbench/install.sh", self.cache,
                               cmd[3], "original"])
        family = cmd[3]
        for link, name in (("target.gguf", chat.heretic_chat.ORIGINAL[family]),
                           ("draft.gguf", chat.heretic_chat.MODELS[family][0])):
            (self.cache/link).unlink(missing_ok=True)
            (self.cache/link).symlink_to(self.root/name)

    def test_public_models_and_defaults(self):
        for family in chat.schema.MODELS:
            opts = chat.options(["--family", family])
            cfg = chat.install(opts)
            self.assertEqual(opts.mode, "spark" if family=="omni" else "flow")
            self.assertTrue(cfg.tree)
            self.assertEqual(cfg.model.name, chat.heretic_chat.ORIGINAL[family])
            self.assertEqual(cfg.draft.name, chat.heretic_chat.MODELS[family][0])
            self.assertEqual(cfg.engine.name, "omni-engine" if family=="omni" else "engine")
            self.assertEqual("VOLNA_DRAFT_IDS" in cfg.tuning, family!="omni")
        self.assertIsNone(chat.install(chat.options(["--mode","greedy"])).draft)

    def test_original_baseline(self):
        for family in chat.schema.MODELS:
            args = chat.options(["--family", family, "--mode", "original"])
            self.assertEqual(args.mode, "greedy")
            self.assertFalse(chat.install(args).tree)

    def test_stale_links_are_rejected(self):
        chat.install(chat.options([]))
        self.run_mock.side_effect = None
        with self.assertRaises(ValueError):
            chat.install(chat.options(["--family", "vl"]))

    def test_invalid_combinations_stop_before_install(self):
        for args in (["--mode","spark"], ["--family","omni","--mode","flow"],
                     ["--chat","--ask","text"], ["--cap","0"], ["--cap","1025"],
                     ["--ask","  "], ["--ask","<|im_start|>"], ["--ask", "x"*8193]):
            with self.subTest(args=args[:1]), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                chat.main(args)
        self.run_mock.assert_not_called()

    def test_running_benchmark_prevents_install(self):
        with (self.cache/"benchmark.lock").open("a") as lock, redirect_stderr(StringIO()):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(chat.main(["--ask","hello"]),1)
        self.run_mock.assert_not_called()

    def test_ask_and_prompt_loop(self):
        for args in (["--ask","hello","--stats"], ["--chat"]):
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr), patch.object(
                    sys, "stdin", StringIO("hello\n\n/exit\nignored\n")), patch.object(
                    chat.app, "worker") as work, patch.object(chat.heretic_chat, "verify_text") as verify, \
                    patch.object(chat.heretic_chat,"check_kernels") as check, \
                    patch.dict(os.environ, VOLNA_DIRECT="1"):
                generate = work.return_value.__enter__.return_value
                def answer(prompt, *params, **options):
                    self.assertIn("hello", prompt)
                    self.assertNotIn("VOLNA_DIRECT", os.environ)
                    self.assertTrue(options["tree"])
                    self.assertEqual(params, (80,256))
                    return dict(text="Hi!", tokens=[1,2], stop="eos", ttft_ms=10, decode_tps=250)
                generate.side_effect = answer
                self.assertEqual(chat.main(args),0)
                self.assertEqual(os.environ["VOLNA_DIRECT"],"1")
                self.assertEqual(stdout.getvalue(),"Hi!\n")
                self.assertEqual("tok/s" in stderr.getvalue(), "--stats" in args)
                generate.assert_called_once()
                verify.assert_called_once()
                check.assert_called_once()


if __name__=="__main__":
    unittest.main()
