"""Public summaries are reproducible, validated and sent by default unless --local is set."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from macbench import cli, measure, machine, schema, share
from benchmarks import summarize
from benchmarks.test_matrix import fixture

ARCHIVE = ROOT/"diagnostics/macbench/m4-max-standard"


class PublicMacTest(unittest.TestCase):
    def setUp(self):
        detail=json.loads((ARCHIVE/"details.json").read_text())
        self.blocks=detail["blocks"]
        self.expected=json.loads((ARCHIVE/"share.json").read_text())
        self.hw=self.expected["hardware"]
        self.out=io.StringIO()
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp=Path(temp.name)

    def simulation(self, argv, interactive=False):
        def measured(cache, suite, **kwargs):
            blocks=self.blocks
            if suite=="quick":
                blocks=deepcopy(blocks[:3])
                for b in blocks:
                    b["rows"]=b["rows"][:4]
                    b["counters"]["joules"]=None
            payload,series=measure.summarize(self.hw,suite,blocks)
            return payload,series,blocks
        def matrix_run(path, family, variant, hardware, calls):
            data = fixture(family, variant, "calls" if calls else "writing")
            data["hardware"] = hardware
            for proof in data["proof"].values():
                proof["gpu"] = hardware["chip"]
            path.write_text(json.dumps(data))
        with patch.object(cli,"CACHE",self.tmp), patch.object(cli,"plan",return_value=[("text","original")]), patch.object(cli.subprocess,"run"), \
             patch.object(cli.measure,"run",side_effect=measured), \
             patch.object(summarize.matrix,"run",side_effect=matrix_run), patch.object(cli.workloads.time,"sleep"), \
             redirect_stdout(self.out), redirect_stderr(self.out):
            return cli.execute(cli.options(argv),interactive)

    def test_aggregate_and_language_replay(self):
        p,s=measure.summarize(self.hw,"standard",self.blocks)
        self.assertEqual(p,self.expected)
        self.assertEqual(len(s["flow"]),2)
        self.assertEqual([r["matches"] for r in p["runs"]],[24]*3)
        self.assertTrue(all(b["metal"]["gpu_verified"] for b in self.blocks))
        schema.validate(p)

    def test_default_upload_and_finder_launch_do_not_prompt(self):
        for argv,interactive in [([],False),([],True),(["--share"],False),
                                  (["--quick"],False),(["--prose-only"],False),(["--standard","--open"],False)]:
            self.out=io.StringIO()
            with self.subTest(argv=argv,interactive=interactive), \
                 patch.object(share,"upload",return_value=("ok",True)) as post, \
                 patch("builtins.input",side_effect=AssertionError("Unexpected prompt")):
                self.assertEqual(self.simulation(argv,interactive),0)
                post.assert_called_once()
                submitted = post.call_args.args[0]
                if "--quick" in argv:
                    self.assertEqual(submitted["suite"], "quick")
                    self.assertNotIn("workloads", submitted)
                elif "--prose-only" in argv:
                    post.assert_called_once_with(self.expected)
                else:
                    self.assertEqual(submitted["protocol"], schema.PROTOCOL_V3)
                    self.assertEqual(submitted["runs"], self.expected["runs"])
                    self.assertEqual(len(submitted["workloads"]), 12)
                    self.assertNotIn("private", str(submitted))
                self.assertTrue(all(v not in str(post.call_args) for v in ("prompt","signature","/Users/","serial")))
                before=self.out.getvalue().split("Decode after first token")[0]
                for text in ("Automatic upload is on","--local",share.URL,"temperature"):
                    self.assertIn(text,before)

    def test_local_disables_upload(self):
        with patch.object(share,"upload") as post, patch("builtins.input") as prompt:
            self.assertEqual(self.simulation(["--local"]),0)
            self.assertEqual(self.simulation(["--local","--open"],True),0)
            self.assertEqual(self.simulation(["--quick","--local"]),0)
            post.assert_not_called()
            prompt.assert_not_called()
            self.assertNotIn("Automatic upload is on",self.out.getvalue())
            self.assertEqual(len(list(self.tmp.rglob("share.json"))),3)
        with redirect_stderr(self.out):
            for arg in (["--local","--share"],["--local","--send","share.json"]):
                self.assertRaises(SystemExit,cli.options,arg)

    def test_consistency_precedes_creation_and_network(self):
        invalid=deepcopy(self.expected)
        invalid["runs"][0]["ru_tps"]=200
        schema.validate(invalid)
        path=self.tmp/"invalid.json"
        path.write_text(json.dumps(invalid))
        with patch.object(share.http.client,"HTTPSConnection") as connection:
            self.assertRaises(ValueError,share.load,path)
            self.assertRaises(ValueError,share.upload,invalid)
            self.blocks[0]["rows"][0]["decode_ms"]+=500
            self.assertEqual(self.simulation([]),2)
            self.assertFalse(list(self.tmp.rglob("share.json")))
            connection.assert_not_called()

    def test_canonical_metrics(self):
        p=deepcopy(self.expected)
        p["runs"][0]["temp_end_c"]=77.0
        raw=share.encode(p)
        p["runs"][0]["temp_end_c"]=77
        self.assertEqual(raw,share.encode(p))

    def test_mismatch_disables_sharing_and_speedup(self):
        self.blocks[2]["rows"][0]["signature"]="0"*64
        with patch.object(share,"upload") as post:
            self.assertEqual(self.simulation([]),2)
            post.assert_not_called()
        self.assertFalse(list(self.tmp.rglob("share.json")))
        self.assertEqual(len(list(self.tmp.rglob("report.html"))),1)
        self.assertNotIn("Flow vs Original",self.out.getvalue())

    def test_offline_retry_is_exactly_the_original_summary(self):
        with patch.object(share,"upload",side_effect=OSError("offline")):
            self.assertEqual(self.simulation([]),3)
        path=next(self.tmp.rglob("share.json"))
        submitted=share.load(path)
        self.assertEqual(submitted["protocol"], schema.PROTOCOL_V3)
        self.assertEqual(submitted["runs"], self.expected["runs"])
        self.assertEqual(path.read_bytes(), share.encode(submitted))
        with patch.object(share,"upload",return_value=("ok",False)) as post:
            self.assertEqual(self.simulation(["--send",str(path)]),0)
            post.assert_called_once_with(submitted)
        self.assertRaises(ValueError,share.load,path.with_name("details.json"))
        path.write_text('{"data":1,"data":2}')
        self.assertRaises(ValueError,share.load,path)

    @unittest.skipUnless(sys.platform=="darwin" and platform.machine()=="arm64","Apple Silicon launcher")
    def test_launcher_preserves_send_directory(self):
        # The fake entry point has no network code, even if path selection regresses.
        project=self.tmp/"client folder"
        (project/"macbench").mkdir(parents=True)
        launcher=project/"Benchmark.command"
        launcher.write_bytes((ROOT/"Benchmark.command").read_bytes())
        (project/"macbench/__init__.py").touch()
        (project/"macbench/cli.py").write_text(
            'import sys, pathlib\ndef main():\n'
            '    assert sys.argv[1:] == ["--send", "share.json"]\n'
            '    print(pathlib.Path(sys.argv[2]).read_text())\n')
        (self.tmp/"share.json").write_text("caller")
        (project/"share.json").write_text("client")
        out=subprocess.check_output(["/bin/bash",str(launcher),"--send","share.json"],cwd=self.tmp,text=True)
        self.assertEqual(out.strip(),"caller")

    def test_upload_error_advice(self):
        for status,reason,retry,hint in [
            (400,"invalid submission",False,"measurements"),
            (413,"body too large",False,"format"),
            (415,"invalid content type",False,"format"),
            (403,"fresh upload ticket required",True,"upload expired"),
            (429,"review queue full",True,"service is busy"),
            (429,"write limit",True,"submission quota"),
            (429,"rate limit",True,"too many requests"),
            (503,"storage unavailable",True,"temporarily unavailable"),
        ]:
            with self.subTest(status=status,reason=reason), \
                 patch.object(share.http.client,"HTTPSConnection") as connection:
                challenge=Mock(status=200)
                challenge.read.return_value=json.dumps({"ticket":"f"*96}).encode()
                error=Mock(status=status)
                error.read.return_value=json.dumps({"error":reason}).encode()
                connection.return_value.getresponse.side_effect=[challenge,error]
                self.out=io.StringIO()
                self.assertEqual(self.simulation([]),3)
                self.assertIn(hint,self.out.getvalue())
                self.assertEqual("--send" in self.out.getvalue(),retry)
                connection.return_value.close.assert_called_once()

    def test_transport_rejects_redirects_and_invalid_challenges(self):
        with patch.object(share.http.client,"HTTPSConnection") as connection:
            response=connection.return_value.getresponse.return_value
            for status in (302,200):
                response.status=status
                response.read.return_value=b'{"id":"unrelated"}'
                with self.assertRaises(OSError):
                    share.upload(self.expected)
            self.assertEqual(connection.return_value.request.call_count,2)
            for request in connection.return_value.request.call_args_list:
                self.assertEqual(request.args[1],share.CHALLENGE)
                self.assertEqual(set(json.loads(request.args[2])),{"sha256"})
            extra=deepcopy(self.expected)
            extra["hardware"]["serial"]="extra"
            self.assertRaises(ValueError,share.upload,extra)
            self.assertEqual(connection.return_value.request.call_count,2)

    def test_transport_verifies_receipt_after_the_challenge(self):
        with patch.object(share.http.client,"HTTPSConnection") as connection:
            conn=connection.return_value
            response=conn.getresponse.return_value
            response.status=200
            response.read.side_effect=[json.dumps({"ticket":"f"*96}).encode(),b'{"id":"wrong"}']
            with self.assertRaisesRegex(OSError,"receipt"):
                share.upload(self.expected)
            self.assertEqual(conn.request.call_count,2)
            args=conn.request.call_args.args
            self.assertEqual(args[1],share.ROUTE)
            self.assertEqual(args[2],share.encode(self.expected))
            self.assertEqual(args[3]["X-Volna-Ticket"],"f"*96)
            conn.close.assert_called_once()

    def test_optional_counters_and_power(self):
        for b in self.blocks:
            b["counters"].update(joules=None,top_pct=None)
            b["start"].update(low=None,temp=None,thermal=None)
            b["supply"]=["ac","battery"]
            for r in b["rows"]:
                r["sensors"].update(temp=None,thermal=None)
        p,_=measure.summarize(self.hw,"standard",self.blocks)
        self.assertEqual(p["power"],"mixed")
        self.assertIsNone(p["low_power"])
        schema.validate(p)
        for r in p["runs"]:
            for field in ("gpu_watts","joules_1k","thermal_max","temp_peak_c","gpu_top_pct"):
                self.assertIsNone(r[field])

    def test_m3_one_channel_and_mini(self):
        with patch.object(machine,"command",return_value='{"sensors":{"Tg0f":56.2,"Tg0x":2.4},"state":0,"low":false}'):
            self.assertEqual(machine.sample(self.tmp)["temp"],56.2)
        with patch.object(machine,"command",side_effect=OSError()):
            self.assertIsNone(machine.sample(self.tmp)["temp"])
        self.expected["hardware"].update(chip="Apple M3",device="MacBook Air",gpu_cores=8)
        schema.validate(self.expected)
        self.expected["hardware"].update(chip="Apple M4",device="Mac mini",gpu_cores=10)
        schema.validate(self.expected)
        trace=[dict(time=k/4,top=12,GPUPH=dict(P10=4,P12=1,OFF=95)) for k in range(5)]
        self.assertEqual(machine.top_ratio(trace,0,1),20)
        self.assertIsNone(machine.top_ratio(trace,0,5))
