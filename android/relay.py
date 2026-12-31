"""Relay a Volna Lab summary already queued on the selected Android device."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from macbench import portable_reports, schema, share

APP = "id.patternvo.volna.bench"


def select(raw, current=None):
    if len(raw) > 256*1024 or b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("Invalid preference file")
    prefs = ET.fromstring(raw)
    if any(item.get("value") != "false" for item in prefs.findall("*[@name='local']")):
        return None
    queue = json.loads(prefs.findtext("string[@name='pending']", "[]"))
    if type(queue) is not list or len(queue)>16:
        raise ValueError("Unexpected queue")
    for body in queue:
        if type(body) is not str or len(body)>8192:
            raise ValueError("Unexpected summary")
        data=json.loads(body)
        portable_reports.validate(data)
        if data.get("platform") != "android" or schema.canonical(data) != body.encode("ascii"):
            raise ValueError("Noncanonical Android summary")
        if current is not None:
            # An automatic run may deliver only its own queued report.
            if (current.get("status")!="done" or current.get("simulated") is not False or
                    current["suite"]!=data["suite"] or len(current["rows"])!=len(data["rows"])):
                continue
            if not all(row["id"]==sample["id"] and
                       row["b"][:3]==[sample["optimized"]["tokens"],
                                      int(sample["optimized"]["decodeMS"]*1000+.5),
                                      int(sample["optimized"]["elapsedMS"]*1000+.5)]
                       for row,sample in zip(data["rows"],current["rows"])):
                continue
        return body.encode("ascii")
    return None


def relay(current=None):
    target = os.environ.get("ANDROID_SERIAL")
    if not target:
        raise ValueError("Select a device")
    sdk=Path(os.environ.get("ANDROID_HOME",Path.home()/"Library/Android/sdk"))
    adb=[sdk/"platform-tools/adb","-s",target]
    if not subprocess.check_output(adb+["get-devpath"],timeout=10,stderr=subprocess.DEVNULL).startswith(b"usb:"):
        raise ValueError("USB required")
    def pending():
        raw=subprocess.check_output(adb+["exec-out","run-as",APP,"cat","shared_prefs/delivery.xml"],
                                    timeout=10,stderr=subprocess.DEVNULL)
        return select(raw,current)
    body=pending()
    if not body:
        if current is None:
            print("No eligible queued summary, or local mode is enabled.")
        return
    key=hashlib.sha256(body).hexdigest()
    # The same ticket endpoint and digest check as on the phone. No host data.
    if pending()!=body:
        raise ValueError("The pending summary changed")
    receipt,_=share._submit(body)
    if receipt!=key:
        raise OSError("No receipt")
    path="files/relay-receipt-"+key+".txt"
    # Signal success through the app's private directory. Only the app
    # can remove its own pending record after matching the exact digest.
    subprocess.run(adb+["shell","run-as",APP,"sh","-c","'printf %s "+key+" > "+path+"'"],
                   check=True,timeout=10,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    print("Volna received the Android summary over USB. Reopen Volna Lab to process the receipt.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--current", type=Path)
    args=ap.parse_args()
    try:
        relay(json.loads(args.current.read_bytes()) if args.current else None)
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError, RecursionError,
            http.client.HTTPException, subprocess.SubprocessError):
        print("USB delivery unconfirmed. The phone retains the pending summary.",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    sys.exit(main())
