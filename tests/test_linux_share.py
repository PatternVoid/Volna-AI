"""Safety checks for the verified CPU summary. No external requests."""
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wide import linux_share as client


def fixture():
    # Stub only the expensive worker replay. The outbound checks run unmodified.
    tasks = {"text":4,"code":4,"familiar":1}
    rows = [{"group":key, "tokens":[11, 42, 77], "total_ms":30, "ttft_ms":10,
             "text":"private output", "prompt":"private input"} for key in tasks for _ in range(tasks[key])]
    summary = {k:{r:dict(requests=n,timing_diagnostic=False) for r in ("greedy","tree")} for k,n in tasks.items()}
    return dict(cpu=dict(model="Intel(R) Xeon(R) Gold 5412U", machine="x86_64", hostname="private host"),
                variant="original", action="check", threads=16, draft_width=8, shortlist=False,
                head4="0", vnni="0", summary=summary, runs=[dict(role=r,rows=rows) for r in ("greedy","tree")])


class LinuxShare(unittest.TestCase):
    def test_local_and_retry(self):
        with TemporaryDirectory() as d, patch.object(client.cpu_card,"render") as verify, \
                patch.object(client.share,"_submit",return_value=("ok",True)) as send, redirect_stdout(io.StringIO()):
            path=Path(d)/"fixture.json"
            path.write_text(json.dumps(fixture()))
            self.assertEqual(client.main(["--report",str(path),"--local"]),0)
            verify.assert_called_once()
            send.assert_not_called()
            summary=path.with_suffix(".share.json")
            self.assertNotIn(b"private",summary.read_bytes())
            self.assertEqual(client.load(summary)["rows"][0]["a"],[8,80000,120000])
            self.assertEqual(client.main(["--send",str(summary)]),0)
            send.assert_called_once_with(summary.read_bytes())

    def test_untrusted_inputs(self):
        with TemporaryDirectory() as d, patch.object(client.share,"_submit") as send, redirect_stderr(io.StringIO()):
            path=Path(d)/"invalid.json"
            path.write_text(json.dumps(fixture()))
            self.assertEqual(client.main(["--report",str(path)]),0)
            with patch.object(client.cpu_card,"render"):
                data=client.summary(fixture())
            for key,value in (("device","personal machine"),("serial",123),("variant","custom"),("threads",True)):
                path.write_text(json.dumps({**data,key:value}))
                self.assertEqual(client.main(["--send",str(path)]),1)
            path.write_bytes(b'{"serial":0}' + b' '*8193)
            self.assertEqual(client.main(["--send",str(path)]),1)
            send.assert_not_called()

    def test_network_failure_keeps_report(self):
        with TemporaryDirectory() as d, patch.object(client.cpu_card,"render"), \
                patch.object(client.share,"_submit",side_effect=OSError()) as send, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path=Path(d)/"ok.json"
            path.write_text(json.dumps(fixture()))
            self.assertEqual(client.main(["--report",str(path)]),0)
            send.assert_called_once()
            self.assertTrue(path.exists() and path.with_suffix(".share.json").exists())
