#!/usr/bin/env python3
"""
Copy videos referenced in a JSON file (by `video_id`) from a source directory
to a destination directory.

Usage:
    python copy_videos_by_id.py \
        --json /path/to/stages.json \
        --src /path/to/source/videos \
        --dst /path/to/destination

Optional flags:
    --recursive          Search the source directory recursively
    --symlink            Symlink instead of copying (much faster, no disk usage)
    --rename-by-index    Prefix destination files with the JSON `index` field
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def build_index(src_dir: Path, recursive: bool) -> dict:
    """Map filename -> full path for every file under src_dir."""
    index = {}
    iterator = src_dir.rglob("*") if recursive else src_dir.iterdir()
    for p in iterator:
        if p.is_file():
            if p.name in index:
                print(f"[warn] duplicate filename: {p.name}", file=sys.stderr)
            index[p.name] = p
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--symlink", action="store_true")
    parser.add_argument("--rename-by-index", action="store_true")
    args = parser.parse_args()

    with open(args.json, "r") as f:
        entries = json.load(f)
    if not isinstance(entries, list):
        sys.exit("JSON root must be a list of entries.")

    if not args.src.is_dir():
        sys.exit(f"Source directory does not exist: {args.src}")
    args.dst.mkdir(parents=True, exist_ok=True)

    print(f"Indexing source: {args.src} (recursive={args.recursive})")
    index = build_index(args.src, args.recursive)
    print(f"Indexed {len(index)} files.")

    found, missing = 0, []
    for entry in entries:
        vid = entry.get("video_id")
        if not vid:
            continue

        # Try exact filename, then basename in case the JSON stores a path
        candidate = index.get(vid) or index.get(os.path.basename(vid))
        if candidate is None:
            missing.append(vid)
            continue

        if args.rename_by_index and "index" in entry:
            dst_name = f"{entry['index']:04d}_{candidate.name}"
        else:
            dst_name = candidate.name
        dst_path = args.dst / dst_name

        if dst_path.exists():
            print(f"[skip] {dst_path.name}")
            found += 1
            continue

        try:
            if args.symlink:
                os.symlink(candidate.resolve(), dst_path)
            else:
                shutil.copy2(candidate, dst_path)
            print(f"[ok]   {candidate.name} -> {dst_path.name}")
            found += 1
        except OSError as e:
            print(f"[err]  {candidate.name}: {e}", file=sys.stderr)

    print(f"\nDone. {'Linked' if args.symlink else 'Copied'}: {found}/{len(entries)}")
    if missing:
        print(f"Missing ({len(missing)}):")
        for m in missing:
            print(f"  - {m}")


if __name__ == "__main__":
    main()

