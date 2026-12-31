"""Small offline checks for the modification installer and mode selection."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from macbench import cli, variants
from public_cli import chat


class HereticTests(unittest.TestCase):
    def test_flags_select_weight_and_decoding_independently(self):
        self.assertFalse(chat.options([]).heretic)
        self.assertTrue(chat.options(["--heretic"]).heretic)
        self.assertEqual(chat.options(["--heretic","--mode","original"]).mode,"greedy")
        self.assertEqual(cli.options(["--heretic"]).variant,"heretic")
        self.assertEqual(cli.options(["--variant","both"]).variant,"both")
        self.assertEqual(cli.options([]).variant,"auto")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stock = Path(tmp.name)/"stock.gguf"
        self.out = Path(tmp.name)/"text.gguf"
        self.path = Path(tmp.name)/"delta.zip"
        self.stock.write_bytes(b'123456789')
        self.meta = dict(bytes=9, chunk=4, source=variants.digest(self.stock),
                         target=hashlib.sha256(b'1234abcdx').hexdigest())
        self.delta = b"".join(i.to_bytes(4,"little") + bytes(a ^ b for a,b in zip(src, dst))
                              for i,src,dst in [(4,b'5678',b'abcd'),(8,b'9',b'x')])

    def package(self, delta):
        with zipfile.ZipFile(self.path, "w") as z:
            z.writestr("manifest.json",json.dumps(self.meta))
            z.writestr("changes.bin",delta)
            z.writestr("NOTICE.txt","test")
            z.writestr("LICENSE.txt","test")
        return dict(self.meta, sha256=variants.digest(self.path), file=self.path.name)

    def test_new_copy_only(self):
        spec = self.package(self.delta)
        variants.apply_delta(self.stock, self.path, self.out, spec)
        self.assertEqual(self.out.read_bytes(), b'1234abcdx')
        self.assertEqual(self.stock.read_bytes(), b'123456789')
        with self.assertRaises(FileExistsError):
            variants.apply_delta(self.stock, self.path, self.out, spec)

    def test_corrupt_input_fails_closed(self):
        for data in (self.delta[:-1], self.delta[:-1]+b'x', self.delta+self.delta, b'junk'):
            with self.assertRaises(ValueError):
                variants.apply_delta(self.stock, self.path, self.out, self.package(data))
            self.assertFalse(self.out.exists())
        spec=self.package(self.delta)
        for field in ("source", "sha256", "target"):
            with self.assertRaises(ValueError):
                variants.apply_delta(self.stock,self.path,self.out,dict(spec, **{field:"0"*64}))
            self.assertFalse(self.out.exists())
