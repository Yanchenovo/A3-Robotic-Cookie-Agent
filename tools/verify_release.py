"""Verify the shipped A25 evidence and optionally prepare the pinned Qwen base."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MODEL = "Qwen3-4B-Instruct-2507"


def manifest(name):
    lines = (ROOT / "docs" / name).read_text(encoding="ascii").splitlines()
    return {path: digest for digest, path in (line.split("  ", 1) for line in lines)}


def verify(root, files):
    for path, digest in files.items():
        with (root / path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise SystemExit(f"Checksum mismatch: {path}")
    print(f"SHA-256 OK: {len(files)} files in {root}")


def rows(name):
    with (ROOT / "docs" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summary():
    suite = rows("a25-default.csv")
    print("Archived A25:", len(suite), "cases,", sum(r["success"] == "True" for r in suite),
          "successful,", sum(int(r["score"]) for r in suite), "points,",
          sum(int(r["model_choices"]) for r in suite), "model choices")
    data = rows("efficiency.csv")
    keys = [(r["task"], r["profile"], r["seed"]) for r in data]
    if len(set(keys)) != 10 or len(set(zip(keys, (r["mode"] for r in data)))) != 20:
        raise SystemExit("Expected ten distinct task/profile/seed pairs")
    for mode in ("rule", "local"):
        group = [r for r in data if r["mode"] == mode]
        seconds = mean(float(r["process_s"]) for r in group)
        energy = mean(float(r["board_wh"]) for r in group)
        memory = mean(float(r["board_peak_mib"]) for r in group) / 1024
        print(f"{mode}: {seconds:.2f} s, {energy:.2f} Wh, {memory:.2f} GiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", action="store_true", help="also verify the local base offline")
    parser.add_argument("--download", action="store_true", help="download and verify the pinned base")
    args = parser.parse_args()
    verify(ROOT, manifest("release.sha256"))
    summary()
    if args.base or args.download:
        base = Path(os.getenv("A3_BASE_MODEL", ROOT / "weights" / MODEL)).expanduser()
        files = manifest("base.sha256")
        if args.download:
            from huggingface_hub import snapshot_download
            snapshot_download(f"Qwen/{MODEL}", revision=REVISION,
                              allow_patterns=list(files), local_dir=base)
        verify(base, files)


if __name__ == "__main__":
    main()
