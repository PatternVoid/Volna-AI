"""An explicitly selected USB phone can relay only validated pending summaries."""
import json
import unittest
from unittest.mock import patch
from xml.sax.saxutils import escape

from android import relay


def prefs(local=False,bad=False):
    summary = dict(protocol="volna-mobile-v1", platform="android", device="Android", config="armv8",
                   os=13, suite="text", reverse=False, rows=[
                       dict(id=key, a=[192,20000,30000,1,1], b=[192,50000,60000,1,1], exact=True, valid=True)
                       for key in ("prose_ru","prose_en")])
    if bad:
        summary["serial"]="private"
    blob=relay.schema.canonical(summary)
    queue=escape(json.dumps([blob.decode()]))
    return (f'<map><boolean name="local" value="{str(local).lower()}"/>'
            f'<string name="pending">{queue}</string></map>').encode(),blob


class Relay(unittest.TestCase):
    def test_filter(self):
        raw,body=prefs()
        self.assertEqual(relay.select(raw),body)
        self.assertIsNone(relay.select(prefs(local=True)[0]))
        self.assertIsNone(relay.select(raw,dict(status="stopped")))
        with self.assertRaises(ValueError):
            relay.select(prefs(bad=True)[0])
        data=dict(status="done",simulated=False,suite="text",rows=[
            dict(id=k,optimized=dict(tokens=192,decodeMS=50,elapsedMS=60)) for k in ("prose_ru","prose_en")])
        self.assertEqual(relay.select(raw,data),body)
        data["rows"][1]["optimized"]["elapsedMS"]+=1
        self.assertIsNone(relay.select(raw,data))

    def test_no_ack_on_failure_or_opt_out(self):
        raw,_=prefs()
        with patch.dict(relay.os.environ,ANDROID_SERIAL="test"), \
             patch.object(relay.subprocess,"check_output",side_effect=[b"usb:1",raw,raw,b"usb:1",raw,prefs(True)[0]]), \
             patch.object(relay.subprocess,"run") as signal, \
             patch.object(relay.share,"_submit",return_value=("bad-id",True)) as submit:
            with self.assertRaises(OSError):
                relay.relay()
            with self.assertRaises(ValueError):
                relay.relay()
            self.assertEqual(submit.call_count,1)
            signal.assert_not_called()
