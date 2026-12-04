#!/usr/bin/env python3
"""
Combine multiple stages.json files into a single JSON file.
All entries are kept, including duplicates.

Usage:
    python combine_stages.py <output.json> <stages1.json> <stages2.json> ...

    or with a glob:
    python combine_stages.py combined_stages.json stages_dir/*.json

Example:
    python combine_stages.py combined_stages.json stages_a.json stages_b.json stages_c.json
"""

import json
import sys
import os


def combine_stages(output_path: str, input_paths: list):
    combined = []
    total_loaded = 0

    for path in input_paths:
        if not os.path.isfile(path):
            print(f"  WARNING: File not found, skipping: {path}")
            continue

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            combined.extend(data.values())
        elif isinstance(data, list):
            combined.extend(data)
        else:
            print(f"  WARNING: Unexpected format in {path}, skipping")
            continue

        total_loaded += len(data)
        print(f"  {path}: {len(data)} entries")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    print(f"\nTotal entries across all files: {total_loaded}")
    print(f"Final combined entries:         {len(combined)}")
    print(f"Saved to {output_path}")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    output_path = sys.argv[1]
    input_paths = sys.argv[2:]

    print(f"Combining {len(input_paths)} files...\n")
    combine_stages(output_path, input_paths)


if __name__ == "__main__":
    main()