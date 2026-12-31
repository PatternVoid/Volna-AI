#!/bin/bash
# Assemble a locally signed, arm64 Android development APK using the SDK tools.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
out="$root/dist/Volna-Android"
app="$root/android/app/src/main"
src=${VOLNA_SOURCE:-"$root"}
if [[ -z "${VOLNA_SOURCE:-}" && -d "$root/dist/Volna-AI" ]]; then
    src="$root/dist/Volna-AI"
fi
sdk=${ANDROID_HOME:-"$HOME/Library/Android/sdk"}
tools="$sdk/build-tools/36.0.0"
jar="$sdk/platforms/android-36/android.jar"
export JAVA_HOME=${VOLNA_JAVA_HOME:-"/Applications/Android Studio.app/Contents/jbr/Contents/Home"}
export PATH="$JAVA_HOME/bin:$PATH"
mkdir -p "$out"
work=$(mktemp -d "$out/apk.XXXXXXXX")
mkdir -p "$work"/{assets,lib/arm64-v8a,classes}
VOLNA_SOURCE="$src" bash "$root/android/native/build.sh"
cp "${VOLNA_ANDROID_NATIVE:-$out/native}/libvolna.so" "$work/lib/arm64-v8a/"
printf '%s\n' "${VOLNA_ARM_ARCH:-armv8-a} / q4_repack=${VOLNA_ANDROID_REPACK:-0}" > "$work/assets/build.txt"
python3 -B -I "$root/ios/assets.py" "$src" "$work"
mv "$work/prompts.json" "$work/assets/"
python3 -B -I "$root/android/agent_tasks.py" "$src" "$work/assets"
"$tools/aapt2" compile --dir "$app/res" -o "$work/res.zip"
"$tools/aapt2" link --manifest "$app/AndroidManifest.xml" --min-sdk-version 28 \
    --target-sdk-version 36 -I "$jar" -A "$work/assets" -o "$work/app.apk" "$work/res.zip"
find "$app/java" -name '*.java' -print |while IFS= read -r file; do printf '"%s"\n' "$file"; done > "$work/sources.list"
javac -encoding UTF-8 -source 8 -target 8 -Xlint:-options -bootclasspath "$jar:$tools/core-lambda-stubs.jar" \
    -d "$work/classes" @"$work/sources.list"
(cd "$work/classes" && jar cf "$work/app.jar" .)
"$tools/d8" --release --lib "$jar" --min-api 28 --output "$work" "$work/app.jar"
(cd "$work" && zip -0 -q app.apk classes.dex lib/arm64-v8a/libvolna.so)
"$tools/zipalign" -P 16 -f 4 "$work/app.apk" "$work/aligned.apk"
# This key is for private testing only. Do not include it in source or packages.
if [[ ! -e "$out/local.p12" ]]; then
    openssl rand -hex 32 > "$out/key.pass"
    keytool -genkeypair -keystore "$out/local.p12" -storetype PKCS12 -storepass:file "$out/key.pass" \
      -alias volna -keyalg RSA -keysize 3072 -validity 3650 -dname "CN=Volna Lab Local Dev" -noprompt
fi
"$tools/apksigner" sign --ks "$out/local.p12" --ks-pass "file:$out/key.pass" --out "$out/VolnaLab.apk" "$work/aligned.apk"
"$tools/apksigner" verify "$out/VolnaLab.apk"
"$tools/zipalign" -c -P 16 4 "$out/VolnaLab.apk"
echo "$out/VolnaLab.apk"
