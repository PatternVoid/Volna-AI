"""Install one pinned Volna Heretic delta locally. No external Python packages."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

MANIFEST = json.loads(Path(__file__).with_suffix(".json").read_bytes())
RELEASE = "https://github.com/PatternVoid/Volna-AI/releases/download/v1.0.0/"


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def apply_delta(stock, archive, target, spec):
    """Verify both inputs and the result. Never unpack paths or replace an existing model."""
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if stock.stat().st_size != spec["bytes"] or digest(stock) != spec["source"]:
        raise ValueError("Unexpected stock model")
    if digest(archive) != spec["sha256"]:
        raise ValueError("Heretic download failed the SHA-256 check")
    size = spec["bytes"]
    chunk = spec["chunk"]
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp, zipfile.ZipFile(archive) as z:
        meta = {k: v for k, v in spec.items() if k not in ("file", "sha256")}
        if json.loads(z.read("manifest.json")) != meta:
            raise ValueError("Incorrect Heretic release metadata")
        out = Path(tmp)/"modified.gguf"
        shutil.copyfile(stock, out)
        last = -1
        with z.open("changes.bin") as changes, out.open("r+b") as file:
            while True:
                data = changes.read(4)
                if not data:
                    break
                offset = int.from_bytes(data, "little")
                if len(data) != 4 or not last < offset < size or offset % chunk:
                    raise ValueError("Invalid model offset")
                last = offset
                n = min(size-offset, chunk)
                diff = changes.read(n)
                if len(diff) != n:
                    raise ValueError("Truncated Heretic delta")
                file.seek(offset)
                value = int.from_bytes(file.read(n), "little") ^ int.from_bytes(diff, "little")
                file.seek(offset)
                file.write(value.to_bytes(n, "little"))
        if digest(out) != spec["target"]:
            raise ValueError("Heretic model failed the final SHA-256 check")
        for source, name in (("NOTICE.txt", "NOTICE.txt"), ("LICENSE.txt", "LFM-LICENSE.txt")):
            dest = target.parent/(target.stem+"-"+name)
            content = z.read(source)
            if dest.exists():
                if dest.is_symlink() or dest.read_bytes() != content:
                    raise ValueError("Unexpected file in variant directory")
            else:
                with dest.open("xb") as f:
                    f.write(content)
        os.link(out, target)


def install(cache, family):
    spec = MANIFEST[family]
    folder = cache/"heretic"
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    target = folder/(family+".gguf")
    if target.exists():
        if digest(target) != spec["target"]:
            raise ValueError("Existing Heretic model does not match this version")
        return
    if shutil.disk_usage(folder).free < spec["bytes"] + 32000000:
        raise OSError("Allow at least 1.1 GB of additional space per Heretic model.")
    print(spec["notice"], file=sys.stderr)
    print("Applying a verified delta to a separate local copy. Stock weights remain available.", file=sys.stderr)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)/spec["file"]
        subprocess.run(["curl", "-q", "-fL", "--proto", "=https", "--proto-redir", "=https",
                        "--connect-timeout", "20", "--retry", "3", "--max-time", "600",
                        "--max-filesize", "32000000", "-#", "-o", path, RELEASE+spec["file"]], check=True)
        apply_delta(cache/spec["name"], path, target, spec)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("family", choices=MANIFEST)
    args = parser.parse_args()
    try:
        install(args.cache, args.family)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(f"Heretic installation stopped. {exc}")
