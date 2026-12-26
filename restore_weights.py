"""Recover the five upstream Qwen shards and verify the archived model manifest."""
import argparse
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "inputs" / "Qwen3-8B"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
SOURCE = f"https://huggingface.co/Qwen/Qwen3-8B/resolve/{REV}/"


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Check local files without downloading.")
    check = ap.parse_args().check
    if MODEL.resolve() != MODEL:
        raise SystemExit("Expected the local inputs/Qwen3-8B directory.")
    entries = (ROOT / "inputs" / "model.sha256").read_text().splitlines()
    for line in entries:
        expected, rel = line.split("  ", 1)
        path = ROOT / rel
        if path.parent != MODEL or path.resolve() != path:
            raise SystemExit(f"Invalid manifest path: {rel}")
        if not path.exists():
            if check or not re.fullmatch(r"model-0000[1-5]-of-00005\.safetensors", path.name):
                raise SystemExit(f"Missing {rel}")
            tmp = path.with_suffix(".safetensors.part")
            print("Downloading", path.name, flush=True)
            with urlopen(SOURCE + path.name, timeout=180) as response, tmp.open("xb") as f:
                try:
                    for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                        f.write(chunk)
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
            if digest(tmp) != expected:
                tmp.unlink()
                raise SystemExit(f"Upstream SHA-256 mismatch: {rel}")
            tmp.replace(path)
        elif digest(path) != expected:
            raise SystemExit(f"Local SHA-256 mismatch, left untouched: {rel}")
        print("OK", rel, flush=True)


if __name__ == "__main__":
    main()
