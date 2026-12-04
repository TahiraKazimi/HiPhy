"""
Evaluate combined (local + global) reward on a dataset of videos.

Expects:
    - A JSON file with a list of prompt entries (each with "prompt", "category", "processes", etc.)
    - A video directory with files named like: {idx}_{category}_ours_{seed}.mp4
      where idx is zero-padded to 3 digits (e.g. 001_simultaneous_rigid_body_ours_2227762652.mp4)

Usage:
    python evaluate_dataset.py \
        --prompts /path/to/prompts.json \
        --video_dir /path/to/ours_no_lora \
        --output results.json \
        --vlm_model Qwen/Qwen2.5-VL-7B-Instruct \
        --alpha 0.5 \
        --tau 2.0
"""

import argparse
import json
import os
import glob
import time
import numpy as np
import torch

from stage_aware_reward_v3 import StageAwareReward
from global_video_reward import GlobalVideoReward, combined_reward


def find_videos_for_prompt(video_dir: str, prompt_idx: int, category: str) -> list:
    """
    Find all video files matching a prompt index and category.
    Files are named like: 001_simultaneous_rigid_body_ours_2227762652.mp4
    """
    prefix = f"{prompt_idx:03d}_{category}"
    pattern = os.path.join(video_dir, f"{prefix}_ours_*.mp4")
    return sorted(glob.glob(pattern))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True, help="Path to prompts JSON file")
    parser.add_argument("--video_dir", required=True, help="Path to video directory")
    parser.add_argument("--output", default="reward_results.json", help="Output results JSON")
    parser.add_argument("--vlm_model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--alpha", type=float, default=0.5, help="Global vs local weight")
    parser.add_argument("--tau", type=float, default=2.0, help="Soft-min temperature")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--start_idx", type=int, default=0, help="Start from this prompt index (for resuming)")
    parser.add_argument("--end_idx", type=int, default=-1, help="End at this prompt index (-1 = all)")
    args = parser.parse_args()

    # Load prompts
    with open(args.prompts) as f:
        prompts = json.load(f)

    if args.end_idx == -1:
        args.end_idx = len(prompts)

    print(f"Loaded {len(prompts)} prompts, evaluating [{args.start_idx}:{args.end_idx}]")
    print(f"Video dir: {args.video_dir}")
    print(f"Alpha: {args.alpha}, Tau: {args.tau}")
    print("=" * 70)

    # ── Initialize reward models (shared VLM) ──────────────────────
    # Load the VLM once via local_reward, then inject into global_reward
    # so we never duplicate or reload the 7B model.

    local_reward = StageAwareReward(
        # vlm_model_path=args.vlm_model,
        # device=args.device,
    )
    # Force-load VLM now
    # local_reward._load_vlm()

    # global_reward_fn = GlobalVideoReward(
    #     vlm_model_path=args.vlm_model,
    #     device=args.device,
    #     w_hps=0.30,
    #     w_pc=0.35,
    #     w_sa=0.35,
    # )
    # # Share the already-loaded VLM — no second load, no offloading
    # global_reward_fn._vlm = local_reward._vlm
    # global_reward_fn._vlm_processor = local_reward._vlm_processor

    # ── Evaluate ────────────────────────────────────────────────────
    all_results = []
    all_combined_scores = []

    for prompt_idx in range(args.start_idx, args.end_idx):
        entry = prompts[prompt_idx]
        caption = entry["prompt"]
        category = entry["category"]

        videos = find_videos_for_prompt(args.video_dir, prompt_idx, category)

        if not videos:
            print(f"\n[{prompt_idx:03d}] SKIPPED — no videos found for category '{category}'")
            continue

        print(f"\n[{prompt_idx:03d}] {caption[:80]}...")
        print(f"  Category: {category} | Videos found: {len(videos)}")

        for video_path in videos:
            video_name = os.path.basename(video_path)
            t0 = time.time()

            try:
                # ── Local reward (stage-aware) ──
                local_result = local_reward.score(
                    video=video_path,
                    gt_entry=entry,
                    caption=caption,
                )

                # ── Global reward (HPSv2 + PC + SA) ──
                # global_result = global_reward_fn.score(
                #     video=video_path,
                #     caption=caption,
                # )

                # ── Combined reward ──
                local_scores = [pr.process_reward for pr in local_result.process_rewards]
                # final_score = combined_reward(
                #     local_scores, global_result,
                #     alpha=args.alpha, tau=args.tau,
                # )

                elapsed = time.time() - t0
                print(local_scores)
            except Exception as e:
                print(f"  ERROR scoring {video_name}: {e}")

def _save_results(output_path, all_results, all_combined_scores, args):
    """Save results to JSON (overwrites each time for crash safety)."""
    summary = {
        "config": {
            "alpha": args.alpha,
            "tau": args.tau,
            "video_dir": args.video_dir,
            "vlm_model": args.vlm_model,
        },
        "summary": {
            "num_videos": len(all_combined_scores),
            "mean_combined": round(float(np.mean(all_combined_scores)), 4) if all_combined_scores else 0,
            "std_combined": round(float(np.std(all_combined_scores)), 4) if all_combined_scores else 0,
            "min_combined": round(float(np.min(all_combined_scores)), 4) if all_combined_scores else 0,
            "max_combined": round(float(np.max(all_combined_scores)), 4) if all_combined_scores else 0,
        },
        "results": all_results,
    }
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)


def _print_summary(all_results, all_combined_scores):
    """Print final stats."""
    successful = [r for r in all_results if "error" not in r]
    failed = [r for r in all_results if "error" in r]

    print(f"Total videos evaluated: {len(all_results)}")
    print(f"  Successful: {len(successful)}")
    print(f"  Failed:     {len(failed)}")

    if all_combined_scores:
        scores = np.array(all_combined_scores)
        print(f"\nCombined reward:")
        print(f"  Mean: {scores.mean():.4f} ± {scores.std():.4f}")
        print(f"  Min:  {scores.min():.4f}")
        print(f"  Max:  {scores.max():.4f}")

        local_scores = [r["local_reward"] for r in successful]
        global_scores = [r["global_reward"] for r in successful]
        print(f"\nLocal reward:  {np.mean(local_scores):.4f} ± {np.std(local_scores):.4f}")
        print(f"Global reward: {np.mean(global_scores):.4f} ± {np.std(global_scores):.4f}")

        # Per-category breakdown
        categories = set(r["category"] for r in successful)
        if len(categories) > 1:
            print(f"\nPer-category breakdown:")
            for cat in sorted(categories):
                cat_scores = [r["combined_reward"] for r in successful if r["category"] == cat]
                print(f"  {cat}: {np.mean(cat_scores):.4f} ± {np.std(cat_scores):.4f} (n={len(cat_scores)})")


if __name__ == "__main__":
    main()