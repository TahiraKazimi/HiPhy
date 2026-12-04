"""
Split MultiPhysics-100 JSON into two files:
  - prompts with exactly 2 processes
  - prompts with exactly 3 processes
"""

import json
import sys
from pathlib import Path


def split_by_process_count(input_path: str):
    with open(input_path) as f:
        data = json.load(f)

    two, three = [], []
    for p in data["prompts"]:
        n = len(p["processes"])
        if n == 2:
            two.append(p)
        elif n == 3:
            three.append(p)

    base = data.copy()

    out_two = {**base, "prompts": two}
    out_three = {**base, "prompts": three}

    stem = Path(input_path).stem
    path_two = Path(input_path).parent / f"{stem}_2proc.json"
    path_three = Path(input_path).parent / f"{stem}_3proc.json"

    with open(path_two, "w") as f:
        json.dump(out_two, f, indent=2)

    with open(path_three, "w") as f:
        json.dump(out_three, f, indent=2)

    print(f"2-process prompts: {len(two):>4}  →  {path_two}")
    print(f"3-process prompts: {len(three):>4}  →  {path_three}")
    skipped = len(data["prompts"]) - len(two) - len(three)
    if skipped:
        print(f"Skipped (other):   {skipped:>4}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python split_by_process_count.py <input.json>")
        sys.exit(1)
    split_by_process_count(sys.argv[1])