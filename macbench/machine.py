"""Local Apple silicon telemetry. An unavailable sensor is never a zero reading."""
from contextlib import ExitStack
import json
import math
import platform
import select
from statistics import median
import subprocess
from tempfile import TemporaryFile
import time

from . import schema

OPTIONAL = (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError)


def command(*args, timeout=4):
    return subprocess.check_output(args, text=True, timeout=timeout, stderr=subprocess.DEVNULL).strip()


def hardware():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Run natively on an Apple silicon Mac, outside Rosetta.")
    chip = command("/usr/sbin/sysctl","-n","machdep.cpu.brand_string")
    if not schema.CHIP.fullmatch(chip):
        raise ValueError("Unsupported Apple silicon chip.")
    ram = round(int(command("/usr/sbin/sysctl","-n","hw.memsize")) / 2**30)
    device, cores = "Mac", None
    # Keep only the marketing model and core count, never write profiler output.
    try:
        info = json.loads(command("/usr/sbin/system_profiler","SPHardwareDataType","SPDisplaysDataType",
                                  "-json",timeout=18))
        name = info["SPHardwareDataType"][0].get("machine_name")
        if name in schema.DEVICES:
            device = name
        for gpu in info["SPDisplaysDataType"]:
            if gpu.get("sppci_model") == chip and str(gpu.get("sppci_cores","")).isdigit():
                cores = int(gpu["sppci_cores"])
                break
    except OPTIONAL + (IndexError, AttributeError):
        pass
    return dict(chip=chip, device=device, gpu_cores=cores, ram_gb=ram,
                macos=int(command("/usr/bin/sw_vers","-productVersion").split(".")[0]))


def supply():
    try:
        line = command("/usr/bin/pmset","-g","batt").splitlines()[0]
        if "AC Power" in line:
            return "ac"
        if "Battery Power" in line:
            return "battery"
    except OPTIONAL + (IndexError,):
        pass
    return "unknown"


def sample(cache):
    raw = {}
    try:
        raw = json.loads(command(cache/"sensors","--gpu"))
        if "state" not in raw:
            raise ValueError
    except OPTIONAL:
        try:
            state, low = map(int,command(cache/"thermal").split())
            raw = dict(state=state, low=bool(low))
        except OPTIONAL:
            raw = {}
    sensors = raw.get("sensors",{})
    temps = [v for k,v in sensors.items() if k.startswith("Tg") and 12 <= v < 125]
    fans = [v for k,v in sensors.items() if k in ("F0Ac","F1Ac")]
    return dict(temp=round(median(temps),2) if temps else None, channels=len(temps),
                fan_rpm=round(median(fans)) if fans else None, thermal=raw.get("state"), low=raw.get("low"))


def top_ratio(trace, start, end):
    # The highest supported P index comes from the channel descriptor, never
    # from the fastest mode seen in this particular run.
    if len(trace)<2 or trace[0]["time"] > start or trace[-1]["time"] < end-.6:
        return None
    top = trace[0]["top"]
    if type(top) is not int or top<1:
        return None
    total, peak = 0,0
    for a,b in zip(trace,trace[1:]):
        if b["time"]>end or a["time"]<start:
            continue
        if not 0 < b["time"]-a["time"] < 1 or b["top"] != top:
            return None
        states=b["GPUPH"]
        peak += states.get(f"P{top}",0)
        total += sum(t for k,t in states.items() if k.startswith("P") and k[1:].isdigit())
    return 100*peak/total if total else None


class Counters(ExitStack):
    """One set of optional helpers per block, independent of the Metal worker."""
    def __init__(self, cache):
        super().__init__()
        self.cache=cache
        self.energy=self.states=None

    def __enter__(self):
        super().__enter__()
        try:
            self.trace=self.enter_context(TemporaryFile())
            self.states=self.enter_context(subprocess.Popen([self.cache/"states","3600","--top"],
                       stdout=self.trace,stderr=subprocess.DEVNULL))
            self.callback(self.states.terminate)
        except OPTIONAL:
            self.states=None
        try:
            p=self.enter_context(subprocess.Popen([self.cache/"energy"],stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE,stderr=subprocess.DEVNULL))
            self.callback(p.terminate)
            if select.select([p.stdout],[],[],2)[0] and p.stdout.readline().strip() == b"ready":
                self.energy=p
        except OPTIONAL:
            self.energy=None
        return self

    def delta(self):
        p=self.energy
        if p is not None:
            try:
                p.stdin.write(b"\n")
                p.stdin.flush()
                if select.select([p.stdout],[],[],2)[0]:
                    d=json.loads(p.stdout.readline())
                    if (0 < d["seconds"] < math.inf and type(d["gpu_nj"]) is int and d["gpu_nj"] >= 0):
                        return d
            except OPTIONAL:
                pass
            self.energy=None
        return None

    def start(self):
        # The Objective-C helper uses NSProcessInfo.systemUptime. Python 3.9
        # on macOS gives monotonic() a process-local origin.
        self.t0=time.clock_gettime(time.CLOCK_UPTIME_RAW) if hasattr(time,"CLOCK_UPTIME_RAW") else time.monotonic()
        self.delta()

    def finish(self):
        end=time.clock_gettime(time.CLOCK_UPTIME_RAW) if hasattr(time,"CLOCK_UPTIME_RAW") else time.monotonic()
        dt=end-self.t0
        out=dict(seconds=dt, joules=None, top_pct=None)
        d=self.delta()
        if d and d["gpu_nj"]>0 and abs(d["seconds"]-dt)<.05:
            out.update(seconds=d["seconds"],joules=d["gpu_nj"]*1e-9)
        if self.states is not None:
            try:
                self.states.terminate()
                self.states.wait(timeout=2)
                self.trace.seek(0)
                out["top_pct"]=top_ratio([json.loads(s) for s in self.trace if s.endswith(b"\n")],self.t0,end)
            except OPTIONAL:
                pass
        return out
