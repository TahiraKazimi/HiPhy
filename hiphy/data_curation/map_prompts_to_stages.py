#!/usr/bin/env python3
"""
Map generic prompts from a JSONL file to physical stages from a stages JSON file.

Matching is done by comparing `extended_prompt` (JSONL) to `caption` (stages.json).
Uses a normalized prefix match to handle minor truncation differences.

Usage:
    python map_prompts_to_stages.py <prompts.jsonl> <stages.json> [output.json]

Arguments:
    prompts.jsonl   - JSONL file with fields: index, generic_prompt, extended_prompt
    stages.json     - JSON dict keyed by video_id, each with: caption, stages, num_stages, etc.
    output.json     - (optional) output path. Defaults to mapped_output.json

Example:
    python map_prompts_to_stages.py prompts.jsonl stages.json mapped.json
"""

import json
import sys
import os
from collections import OrderedDict


def normalize(text: str) -> str:
    """Normalize text for matching: lowercase, collapse whitespace, strip."""
    return " ".join(text.lower().split())


def build_caption_index(stages_data: dict, prefix_len: int = 200) -> dict:
    """
    Build a lookup from normalized caption prefix -> (video_id, entry).
    Uses first `prefix_len` characters after normalization to handle truncation.
    """
    index = {}
    for video_id, entry in stages_data.items():
        caption = entry.get("caption", "")
        key = normalize(caption)[:prefix_len]
        if key in index:
            # Collision — try longer prefix
            existing_caption = normalize(stages_data[index[key][0]]["caption"])
            new_caption = normalize(caption)
            # Use full text as key for both
            index[existing_caption] = index.pop(key)
            index[new_caption] = (video_id, entry)
        else:
            index[key] = (video_id, entry)
    return index


def match_prompt_to_stages(extended_prompt: str, caption_index: dict, prefix_len: int = 200):
    """
    Try to match an extended_prompt to a stages entry.
    Returns (video_id, entry) or (None, None).
    """
    key = normalize(extended_prompt)[:prefix_len]

    # 1. Exact prefix match
    if key in caption_index:
        return caption_index[key]

    # 2. Fallback: check if any caption prefix starts with our prefix or vice versa
    for caption_key, (video_id, entry) in caption_index.items():
        if caption_key.startswith(key[:100]) or key.startswith(caption_key[:100]):
            return (video_id, entry)

    return (None, None)


def map_prompts_to_stages(jsonl_path: str, stages_path: str, output_path: str):
    """Main mapping function."""

    # Load JSONL
    jsonl_entries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                jsonl_entries.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  WARNING: Skipping malformed line {line_num}: {e}")

    print(f"Loaded {len(jsonl_entries)} entries from {jsonl_path}")

    # Load stages
    with open(stages_path, "r", encoding="utf-8") as f:
        stages_data = json.load(f)

    print(f"Loaded {len(stages_data)} entries from {stages_path}")

    # Build caption index
    caption_index = build_caption_index(stages_data)

    # Map
    results = []
    matched = 0
    unmatched = 0
    unmatched_indices = []

    for entry in jsonl_entries:
        idx = entry.get("index", None)
        generic_prompt = entry.get("generic_prompt", "")
        extended_prompt = entry.get("extended_prompt", "")

        video_id, stages_entry = match_prompt_to_stages(extended_prompt, caption_index)

        if stages_entry is not None:
            matched += 1
            results.append({
                "index": idx,
                "generic_prompt": generic_prompt,
                "video_id": video_id,
                "label": stages_entry.get("label", ""),
                "physics_domain": stages_entry.get("physics_domain", ""),
                "num_stages": stages_entry.get("num_stages"),
                "stages": stages_entry.get("stages"),
            })
        else:
            unmatched += 1
            unmatched_indices.append(idx)

    # Save
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Summary
    print(f"\nResults:")
    print(f"  Matched:   {matched}")
    print(f"  Unmatched: {unmatched}")
    if unmatched_indices:
        print(f"  Unmatched indices: {unmatched_indices[:20]}{'...' if len(unmatched_indices) > 20 else ''}")
    print(f"\nSaved to {output_path}")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    jsonl_path = sys.argv[1]
    stages_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "mapped_output.json"

    if not os.path.isfile(jsonl_path):
        print(f"Error: JSONL file not found: {jsonl_path}")
        sys.exit(1)
    if not os.path.isfile(stages_path):
        print(f"Error: Stages file not found: {stages_path}")
        sys.exit(1)

    map_prompts_to_stages(jsonl_path, stages_path, output_path)


if __name__ == "__main__":
    main()