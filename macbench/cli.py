"""Compare LFM3 models across six English and Russian workloads. Automatic summary upload unless you use --local."""
import argparse
import datetime
import fcntl
import http.client
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import mkdtemp

from . import measure, profiles, report, schema, share, workloads

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home()/"Library/Application Support/Volna/macbench"
NOTICE = ("Volna requests a single-use ticket with the summary hash. It then sends model and weight variant, Mac specifications, "
          "test settings, performance, token agreement, task check counts, temperature and energy metrics for review at "
          f"{share.URL}\n"
          "New measurements also notify the operator via Telegram.\n"
          "Prompts, generated text, file paths, serial numbers and raw traces stay on your Mac.")


def options(argv):
    p = argparse.ArgumentParser(prog="bash Benchmark.command",description=__doc__)
    suite=p.add_mutually_exclusive_group()
    suite.add_argument("--quick",dest="suite",action="store_const",const="quick",help="4 prose prompts per mode, one round, no matrix")
    suite.add_argument("--standard",dest="suite",action="store_const",const="standard",help="12 prose prompts twice per mode, then 52 paired workload comparisons (default)")
    p.add_argument("--prose-only",action="store_true",help="skip the extra workload comparisons")
    p.add_argument("--model","--family",dest="family", choices=("all", *schema.MODELS),
                   help="model family (default: all three, on the same RU/EN text tasks)")
    weights_group = p.add_mutually_exclusive_group()
    weights_group.add_argument("--heretic", dest="variant", action="store_const", const="heretic",
                               help="install and test the modified Heretic weights")
    weights_group.add_argument("--variant",choices=("auto","both",*schema.VARIANTS),
                   help="weight sets (default: original plus available local Heretic files)")
    p.add_argument("--weights",type=Path, help="directory of local Heretic files: text.gguf, vl.gguf, omni.gguf")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--share",action="store_true",help="send this run's validated summary to "+share.URL+" (default)")
    mode.add_argument("--local",dest="share",action="store_false",help="keep results on this Mac and skip the upload")
    mode.add_argument("--send",metavar="SHARE_JSON",type=Path,help="explicitly send an already saved share.json without rerunning")
    p.add_argument("--open",action="store_true",help="open the standalone HTML report")
    p.set_defaults(share=True)
    args=p.parse_args(argv)
    if args.send and (args.suite or args.open or args.family or args.variant or args.weights or args.prose_only):
        p.error("--send needs only the path of an existing share.json")
    args.suite = args.suite or "standard"
    args.family = args.family or "all"
    args.variant = args.variant or "auto"
    if args.weights is not None:
        args.weights = args.weights.expanduser().resolve()
    return args


def fmt(v):
    return "—" if v is None else f"{v:.1f}"


def results(payload):
    rows=payload["runs"]
    print("\nDecode after first token · temperatures in °C · energy for 1,000 output tokens")
    print("mode      tok/s      RU      EN  TTFT ms  wall ms   start     end    peak   GPU W       J     match")
    for r in rows:
        values=("tps","ru_tps","en_tps","ttft_ms","wall_ms","temp_start_c","temp_end_c","temp_peak_c",
                "gpu_watts","joules_1k")
        print(f'{schema.MODE_LABELS[r["mode"]]:8s}'+"".join(f"{fmt(r[k]):>8}" for k in values)+f' {r["matches"]:>4}/{r["responses"]}')
    if all(r["matches"]==r["responses"] for r in rows):
        print(f'{rows[2]["mode"].capitalize()} vs Original   {rows[2]["tps"]/rows[0]["tps"]:.2f}×   •   All token sequences match.')
    else:
        print("Token mismatch. No speedup claim or submission for this run.")
    if (payload["power"]!="ac" or payload["low_power"] is not False
            or any(r["thermal_max"]!=0 for r in rows)):
        print("Power or thermal conditions are non-nominal or unknown. Excluded from the main comparison.")
    if payload["suite"]=="quick":
        print("Quick sample. Run --standard for the full comparison.")


def save(folder, payload, series, blocks):
    def write(name,obj):
        (folder/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    write("details.json", dict(summary=payload,temperatures=series,blocks=blocks))
    (folder/"report.html").write_text(report.render(payload,series),encoding="utf-8")
    try:
        raw = share.encode(payload)
    except ValueError as e:
        print(f"Local report only. {e}",file=sys.stderr)
        return None
    # Store the compact wire form so --send can read it within the 8 KiB limit.
    (folder/"share.json").write_bytes(raw)
    return folder/"share.json"


def send(payload,path):
    print("Submitting summary to",share.URL)
    try:
        key,created = share.upload(payload)
    except (ValueError,share.Rejected) as e:
        print(f"Upload rejected ({e}). Local file retained at {path}.",file=sys.stderr)
        return 3
    except (OSError,http.client.HTTPException) as e:
        print(f"Upload not confirmed ({e}). Local file retained. Retry later with",file=sys.stderr)
        print("bash Benchmark.command --send",shlex.quote(str(path.absolute())),file=sys.stderr)
        return 3
    print("Queued for review" if created else "Previously received",key)
    return 0


def plan(args):
    families = list(schema.MODELS) if args.family == "all" else [args.family]
    jobs = []
    for family in families:
        if args.variant != "heretic":
            jobs.append((family, "original"))
        if args.variant in ("heretic","both") or (args.variant == "auto"
                and (profiles.weight_directory(family, args.weights)/(family+".gguf")).is_file()):
            jobs.append((family, "heretic"))
    return jobs


def execute(args, interactive):
    if args.send is not None:
        print(NOTICE,flush=True)
        return send(share.load(args.send),args.send)
    jobs = plan(args)
    extended = args.suite == "standard" and not args.prose_only
    print("Volna Mac Benchmark · Russian and English text")
    if extended:
        print("Standard adds 52 pairs per model and weight set across prose, math, Python, tables, JSON and tool calls.")
        print("No generated code or tools are executed. Use --prose-only to skip these pairs.")
    print("Queue · " + ", ".join(f"{family} {variant}" for family,variant in jobs))
    if args.share:
        print("Automatic upload is on for this run. Press Ctrl+C and rerun with --local to skip it.")
        print(NOTICE)
    else:
        print("Local mode. Results stay on your Mac.")
    print("First use downloads public models and build files. When requested, Heretic applies verified changes locally to a separate copy.",flush=True)
    CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
    errors = 0
    items = []
    with (CACHE/"benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another Mac benchmark is running.")
        reports=CACHE/"reports"
        reports.mkdir(mode=0o700,exist_ok=True)
        root=Path(mkdtemp(prefix=datetime.datetime.now().strftime("%Y%m%d-%H%M%S-"),dir=reports))
        for index,(family,variant) in enumerate(jobs,1):
            name = f"{family}-{variant}"
            print(f"\nModel {index}/{len(jobs)} · {schema.MODELS[family]} · {variant}",flush=True)
            install=["/bin/bash",str(ROOT/"macbench/install.sh"),str(CACHE),family,variant]
            weights = profiles.weight_directory(family, args.weights)
            if variant == "heretic":
                install.append(str(weights))
            try:
                subprocess.run(install,cwd=ROOT,check=True)
                payload,series,blocks=measure.run(CACHE,args.suite,family=family,variant=variant,
                                                  weights=weights)
            except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as e:
                print(f"{name} stopped. {e}",file=sys.stderr)
                errors=max(errors,1)
                if "thermal pressure" in str(e).lower():
                    break
                continue
            if (payload["model"],payload.get("variant","original")) != (schema.MODELS[family],variant):
                raise RuntimeError("Measured weights do not match the requested run.")
            results(payload)
            folder = root/name if len(jobs)>1 else root
            folder.mkdir(mode=0o700,exist_ok=True)
            path=save(folder,payload,series,blocks)
            stop = False
            if path and extended:
                try:
                    full = workloads.collect(folder, payload)
                except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, ImportError) as e:
                    print(f"{name} workload comparison stopped. Keeping only the prose report. {e}", file=sys.stderr)
                    errors = max(errors, 1)
                    stop = "thermal pressure" in str(e).lower()
                else:
                    payload = full
                    workloads.display(payload["workloads"])
                    path = save(folder, payload, series, blocks)
            print("Local report",folder/"report.html")
            items.append((payload, name+"/report.html"))
            if len(jobs)>1:
                # Keep a usable overview if the user stops between models.
                (root/"report.html").write_text(report.overview(items), encoding="utf-8")
            if not path:
                errors=max(errors,2)
                continue
            print("Public summary",path)
            if args.share:
                errors=max(errors,send(payload,path))
            else:
                print("Summary not sent.")
            if stop:
                break
    if items:
        print("Benchmark report",root/"report.html")
        if args.open or interactive:
            try:
                subprocess.run(["/usr/bin/open",root/"report.html"],check=True)
            except (OSError,subprocess.CalledProcessError):
                print("Open the HTML file manually.",file=sys.stderr)
    return errors


def main(argv=None):
    os.umask(0o077)
    interactive = not (sys.argv[1:] if argv is None else argv) and sys.stdin.isatty()
    args=options(argv)
    try:
        return execute(args,interactive)
    except KeyboardInterrupt:
        print("\nInterrupted.",file=sys.stderr)
        return 130
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as e:
        print(f"Benchmark stopped. {e}",file=sys.stderr)
        return 1
