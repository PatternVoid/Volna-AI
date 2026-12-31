"""Install assets or run a paired benchmark on an explicitly named development iPhone."""
import argparse
import hashlib
import json
import os
import plistlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

ASSETS = [
    ("macbench/24576.ids", "2481207881e6dcc9855f1acd8e7b45291d68abbe15387b4c1892ed9e677b90ac"),
    ("LFM3-1.7B-DFlash2-Q4_0.gguf", "21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707"),
    ("LFM3-1.7B-QAD-Q4_0.gguf", "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"),
]
BUILD = Path(__file__).resolve().parents[1] / "dist" / "Volna-iOS"


def device(args, action, *options, timeout=35):
    cmd = ["xcrun", "devicectl", "device", *action.split(), "--device", args.device,
           "--timeout", str(timeout), *map(str, options)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        # Keep diagnostics private and do not echo the device identifier.
        (BUILD / "device-error.log").write_text(proc.stdout)
        raise SystemExit(f"{action} failed. See dist/Volna-iOS/device-error.log")


def files(args):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "listing.json"
        device(args, "info files", *args.domain, "--subdirectory", "Documents", "--no-recurse",
               "--json-output", path)
        return {item["name"]: item["metadata"]["size"]
                for item in json.loads(path.read_text())["result"]["files"]
                if item["resources"]["isReadable"] and not item["resources"]["isSymbolicLink"]}


def transfer(args):
    sizes = files(args)
    for rel, checksum in ASSETS:
        path = args.models / rel
        name = path.name
        size = path.stat().st_size
        offset = sizes.get(name, 0)
        if offset > size:
            raise SystemExit("Unexpected larger file on device: " + name)
        if offset == size or (offset and sizes.get(name + ".tail") == size - offset):
            print(name, "present, verified by the app at launch", flush=True)
            continue
        h = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(4194304), b""):
                h.update(block)
        if h.hexdigest() != checksum:
            raise SystemExit("Unexpected local SHA-256: " + name)
        with tempfile.TemporaryDirectory(dir=BUILD) as d:
            src = path
            if offset:
                src = Path(d) / (name + ".tail")
                with path.open("rb") as data, src.open("wb") as target:
                    data.seek(offset)
                    shutil.copyfileobj(data, target, 4194304)
            print(f"Sending {src.name}, {size-offset:,} bytes", flush=True)
            device(args, "copy to", *args.domain, "--source", src, "--destination",
                   "Documents/" + src.name, timeout=2400)
            if files(args).get(src.name) != size - offset:
                raise SystemExit("Incomplete transfer: " + name)
            print("Transferred", src.name, flush=True)


def read_report(args):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "report.json"
        device(args, "copy from", *args.domain, "--source", "Documents/volna.json", "--destination", out)
        data = json.loads(out.read_text())
        if data.get("simulated") is not False:
            raise SystemExit("Unexpected simulator result")
        return data


def run(args):
    flags = ["--auto"]
    if args.local:
        flags.append("--local")
    elif args.suite != "smoke" and args.tree == 8:
        print("After a completed test, the phone sends device class, iOS major version, timings, thermal levels and checks to volna.patternvo.id unless local-only mode is on. Pass --local to disable.",flush=True)
    if args.suite != "paired":
        flags.append("--" + args.suite)
    if args.reverse:
        flags.append("--reverse")
    if args.wait_cool:
        flags.append("--wait-cool")
    if args.tree != 8:
        flags.append("--tree15" if args.tree == 15 else "--adaptive")
    start = time.time()
    device(args, "process launch", "--terminate-existing", args.bundle, *flags, timeout=60)
    for _ in range(72):
        time.sleep(5)
        data = read_report(args)
        if data.get("started", 0) < start - 3:
            raise SystemExit("No fresh result. Check device clock, weights and app state.")
        print(data["status"], len(data["rows"]), flush=True)
        if data["status"] != "running":
            save(data)
            return
    raise SystemExit("No completed report within the polling period.")


def save(data):
    stamp = str(round(data["started"] * 1000))
    path = BUILD / ("iphone-" + stamp + ".json")
    if not path.exists() or json.loads(path.read_text())["status"] == "running":
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(path.name, data["status"], len(data["rows"]), data.get("error", ""))
    for row in data["rows"]:
        print(row["id"], "exact", row["exact"], "checked gain", row.get("speedup", "—"))
    if data["status"] in ("failed", "stopped"):
        raise SystemExit(1)


def main():
    os.umask(0o077)
    BUILD.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["files", "weights", "run", "fetch"])
    parser.add_argument("--device", required=True, help="CoreDevice identifier of the paired phone")
    parser.add_argument("--models", default=Path.home() / "Library/Application Support/Volna", type=Path)
    parser.add_argument("--suite", choices=["smoke","paired","text","tools"], default="paired")
    parser.add_argument("--tree", choices=[8,15,0], type=int, default=8, help="0 for dynamic width")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--local", action="store_true", help="Disable benchmark uploads for this launch")
    parser.add_argument("--wait-cool", action="store_true", help="Wait for nominal or 45 s of stable fair temperature before loading")
    args = parser.parse_args()
    plist = BUILD / "iphoneos/VolnaBench.app/Info.plist"
    if not plist.is_file():
        parser.error("Build the device app first with bash ios/build.sh iphoneos")
    args.bundle = plistlib.loads(plist.read_bytes())["CFBundleIdentifier"]
    if os.environ.get("VOLNA_BUNDLE_ID", args.bundle) != args.bundle:
        parser.error("Rebuild with the selected VOLNA_BUNDLE_ID")
    args.domain = ["--domain-type", "appDataContainer", "--domain-identifier", args.bundle]
    if args.command == "files":
        for key, value in files(args).items():
            if key.endswith((".ids", ".gguf", ".tail", ".json", ".txt")):
                print(key, value)
    elif args.command == "weights":
        transfer(args)
    elif args.command == "run":
        run(args)
    else:
        save(read_report(args))


if __name__ == "__main__":
    main()
