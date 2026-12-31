"""Locally sign only the developer's own Volna Lab device build."""
import argparse
from datetime import datetime
from hashlib import sha1
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import tempfile

APP = Path(__file__).resolve().parents[1] / "dist/Volna-iOS/iphoneos/VolnaBench.app"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="iOS development .mobileprovision file")
    args = parser.parse_args()
    if not (APP / "Info.plist").is_file():
        parser.error("Build the device app first with bash ios/build.sh iphoneos")
    info = plistlib.loads((APP / "Info.plist").read_bytes())
    bundle = os.environ.get("VOLNA_BUNDLE_ID")
    if not bundle or bundle != info["CFBundleIdentifier"] or info["CFBundleExecutable"] != "VolnaBench":
        parser.error("Set VOLNA_BUNDLE_ID to the identifier used for the device build")
    profile = plistlib.loads(subprocess.check_output(["security","cms","-D","-i",args.profile]))
    allowed = profile["Entitlements"]
    team = profile["TeamIdentifier"][0]
    prefix = profile["ApplicationIdentifierPrefix"][0]
    app_id = prefix + "." + bundle
    if (allowed.get("application-identifier") not in (app_id, prefix + ".*")
            or allowed.get("com.apple.developer.team-identifier") != team
            or not allowed.get("get-task-allow") or not profile.get("ProvisionedDevices")
            or "iOS" not in profile.get("Platform", [])
            or profile["ExpirationDate"] <= datetime.utcnow()):
        parser.error("Use an unexpired iOS development profile for this app and phone")
    text = subprocess.check_output(["security","find-identity","-v","-p","codesigning"], text=True)
    fingerprints = set(re.findall(r"(?m)^\s*\d+\)\s+([0-9A-F]{40})\s",text))
    # The keychain CLI identifies local signing identities by certificate fingerprint.
    supported = [sha1(cert).hexdigest().upper() for cert in profile["DeveloperCertificates"]]
    identity = next((item for item in supported if item in fingerprints), None)
    if not identity:
        parser.error("No valid local signing identity matches this profile")
    entitlements = {"application-identifier": app_id,
                    "com.apple.developer.team-identifier": team,
                    "get-task-allow": True}
    shutil.copyfile(args.profile,APP / "embedded.mobileprovision")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "Entitlements.plist"
        path.write_bytes(plistlib.dumps(entitlements))
        for item in APP.rglob("*"):
            if item.is_symlink():
                parser.error("Unexpected symlink in the app bundle")
            item.chmod(0o755 if item.is_dir() or item.name == "VolnaBench" else 0o644)
        APP.chmod(0o755)
        subprocess.run(["codesign","-f","-s",identity,"--timestamp=none","--generate-entitlement-der",
                        "--entitlements",path,APP],check=True)
        subprocess.run(["codesign","--verify","--strict",APP],check=True)


if __name__ == "__main__":
    main()
