#!/bin/bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
out="$root/dist/Volna-Android"
adb="${ANDROID_HOME:-$HOME/Library/Android/sdk}/platform-tools/adb"
models="${VOLNA_MODELS:-$HOME/Library/Application Support/Volna}"
id=id.patternvo.volna.bench
target=${ANDROID_SERIAL:?Set ANDROID_SERIAL to the intended device}
function phone_adb() { "$adb" -s "$target" "$@"; }
if [[ $(phone_adb get-state) != device ]]; then echo 'Unlock your phone and authorize USB debugging.' >&2; exit 1; fi
case ${1:-} in
    install)
        if ! phone_adb shell getprop ro.product.cpu.abilist |grep -q 'arm64-v8a'; then echo '64-bit ARM device required.' >&2; exit 1; fi
        if [[ $(phone_adb shell getprop ro.build.version.sdk | tr -d '\r') -lt 28 ]]; then echo 'Android 9+ required.' >&2; exit 1; fi
        if phone_adb shell pm path "$id" |grep -q 'package:'; then
            if [[ ${2:-} != --update ]]; then echo "Volna Lab already installed. Use install --update to upgrade it."; exit 1; fi
        fi
        phone_adb install --no-incremental -r "$out/VolnaLab.apk"
        ;;
    weights)
        phone_adb shell "run-as $id mkdir -p files"
        for file in "$models/macbench/24576.ids" "$models/LFM3-1.7B-DFlash2-Q4_0.gguf" "$models/LFM3-1.7B-QAD-Q4_0.gguf"; do
            name=$(basename "$file")
            digest=$(shasum -a 256 "$file" |cut -d' ' -f1)
            if phone_adb shell "run-as $id sha256sum files/$name" 2>/dev/null |grep -q "^$digest "; then echo "$name verified"; continue; fi
            echo "Sending $name"
            phone_adb shell -T "run-as $id sh -c 'cat > files/$name.part'" < "$file"
            phone_adb shell "run-as $id sha256sum files/$name.part" |grep -q "^$digest "
            phone_adb shell "run-as $id mv files/$name.part files/$name"
            echo "$name verified"
        done
        ;;
    run)
        shift
        args=()
        local_only=false
        for arg in "$@"; do
            if [[ $arg == --local ]]; then local_only=true; else args+=("$arg"); fi
        done
        (( ${#args[@]} <= 3 )) || exit 2
        suite=${args[0]:-paired}; case "$suite" in paired|text|tools|smoke|agent) ;; *) exit 2 ;; esac
        reverse=${args[1]:-false}; case "$reverse" in true|false) ;; *) exit 2 ;; esac
        cool=${args[2]:-true}; case "$cool" in true|false) ;; *) exit 2 ;; esac
        if [[ $local_only == true || $suite == smoke ]]; then
            echo 'Local report only.'
        else
            echo 'Completed phone benchmarks automatically send device class, Android version, configuration, timings, checks and thermal status to https://volna.patternvo.id unless local mode is enabled. Use --local to opt out. No prompts, outputs or serial numbers.'
        fi
        phone_adb shell am start -S -W -n "$id/.DeviceRun" --ez auto true --es suite "$suite" --ez reverse "$reverse" --ei tree 8 --ez waitCool "$cool" --ez local "$local_only"
        ;;
    relay) exec python3 -I -B "$root/android/relay.py" ;;
    stage) phone_adb shell "run-as $id cat files/last-stage.txt"; echo ;;
    fetch)
        path="$out/android-$(date -u +%Y%m%d-%H%M%S).json"
        name=volna.json
        if [[ ${2:-} == agent ]]; then name=agent.json; fi
        phone_adb exec-out run-as "$id" cat "files/$name" > "$path"
        python3 -B - "$path" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
r=json.loads(p.read_text())
print(p.name, r["hardware"],r["os"], "emulator" if r["simulated"] else "physical", r["status"], r.get("error", ""))
for row in r["rows"]:
    if r["suite"]=="agent":
        print(row["id"],row["optimized"]["valid"],round(row["optimized"]["elapsedMS"]), "ms")
        continue
    print(row["id"], row["exact"],row["optimized"].get("valid"),row["optimized"]["tokens"], "" if r["simulated"] else row.get("speedup"))
PY
        ;;
    *) echo 'Use install [--update], weights, run [smoke|paired|text|tools|agent] [reverse] [waitCool] [--local], stage, relay or fetch.'; exit 2 ;;
esac
