"""Log Android thermal samples during single-call agent turns or paired prose."""
from pathlib import Path
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

PKG = "id.patternvo.volna.bench"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "Volna-Android"
SDK = Path(os.environ.get("ANDROID_HOME",Path.home()/"Library/Android/sdk"))
ADB = SDK / "platform-tools/adb"

def shell(command):
    device = os.environ["ANDROID_SERIAL"]
    if not device:
        raise ValueError("Specify ANDROID_SERIAL")
    return subprocess.check_output([ADB,"-s",device,"shell",command],text=True,timeout=15).strip()

def sample():
    text = shell("run-as "+PKG+" cat files/last-stage.txt; echo; "
                 "dumpsys battery | grep -E 'USB powered|temperature'; "
                 "dumpsys thermalservice | grep -E 'Thermal Status:|mName=SKIN,' | head -2")
    def field(pattern):
        match = re.search(pattern,text)
        return match[1] if match else None
    skin = field(r"mValue=([\d.]+), mType=3, mName=SKIN,")
    battery = field(r"temperature:\s*(\d+)")
    return dict(stage=text.splitlines()[0],android=field(r"Thermal Status: (\d+)"),
                skinC=float(skin) if skin else None,batteryC=int(battery)/10 if battery else None,
                usb=field(r"USB powered: (\w+)"))

def run(suite, local=False):
    os.umask(0o077)
    folder=OUT/time.strftime(suite+"-%Y%m%d-%H%M%S",time.gmtime())
    report="agent.json" if suite=="agent" else "volna.json"
    folder.mkdir(parents=True)
    if shell("getprop ro.kernel.qemu") == "1":
        raise SystemExit("Thermal measurements require a phone")
    if not shell("pm path " + PKG).startswith("package:"):
        raise SystemExit("Install Volna Lab first")
    print(folder.name, flush=True)
    first=sample()
    t0=time.monotonic()
    with (folder/"sensors.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=["seconds",*first],lineterminator="\n")
        writer.writeheader()
        writer.writerow(dict(seconds=0,**dict(first,stage="Before launch")))
        file.flush()
        command=["bash",ROOT/"android/device.sh","run",suite,"false","true"]
        if local:
            command.append("--local")
        else:
            print("If the phone cannot confirm delivery, the USB host will try the same summary. Use --local to disable both.")
        subprocess.run(command,check=True)
        previous=None
        for _ in range(300 if suite=="text" else 165):
            time.sleep(2)
            s=sample()
            t=round(time.monotonic()-t0,1)
            writer.writerow(dict(seconds=t,**s))
            file.flush()
            if s["stage"]!=previous:
                print(t, s["stage"],s["skinC"],s["batteryC"],flush=True)
                previous=s["stage"]
            if s["stage"] in ("failed","done","stopped"):
                data=json.loads(shell("run-as " + PKG + " cat files/" + report))
                (folder/report).write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
                print(data["status"], data.get("error",""))
                if data["status"]!="done" or data["suite"]!=suite or data["simulated"] is not False:
                    raise SystemExit(1)
                if not local:
                    # Let normal direct delivery finish first. Only the new run
                    # can be relayed. Earlier summaries need an explicit retry.
                    time.sleep(5)
                    subprocess.run([sys.executable,"-I","-B",ROOT/"android/relay.py",
                                    "--current",folder/report],check=False)
                if suite=="text":
                    subprocess.run([sys.executable,"-B",ROOT/"android/report.py",folder/report],check=True)
                    return
                for r in data["rows"]:
                    m=r["optimized"]
                    print(r["id"],round(m["elapsedMS"]),m["valid"],r["afterIdle"])
                if len(data["rows"]) != 4 or not all(r["optimized"]["valid"] for r in data["rows"]):
                    raise SystemExit("Check individual tool responses.")
                return
    raise SystemExit("No final report within the observation window")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text",action="store_true",help="Run both prose pairs with cooling intervals")
    parser.add_argument("--local",action="store_true",help="Do not send the measurement summary")
    args=parser.parse_args()
    run("text" if args.text else "agent",args.local)
