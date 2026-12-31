#!/bin/bash
# Offline desktop tests with the Android Studio JSON implementation.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
studio="${ANDROID_STUDIO_HOME:-/Applications/Android Studio.app/Contents}"
export JAVA_HOME="${VOLNA_JAVA_HOME:-$studio/jbr/Contents/Home}"
lib="${VOLNA_LAYOUTLIB:-$studio/plugins/design-tools/lib/layoutlib.jar}"
dir="$root/android/app/src/main/java/id/patternvo/volna/bench"
out="$root/dist/Volna-Android/share-test"
mkdir -p "$out"
"$JAVA_HOME/bin/javac" -cp "$lib" -d "$out" "$dir/Task.java" "$dir/VolnaShare.java" "$dir/RelayReceipts.java" "$root/android/tests/ShareTest.java"
"$JAVA_HOME/bin/java" -cp "$out:$lib" id.patternvo.volna.bench.ShareTest "$root/android/measurements"
