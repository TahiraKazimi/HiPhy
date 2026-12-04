"""
Test script for StageAwareReward (Multi-Process)
=================================================

Tests both:
  1. score()            — VLM extracts stages from a real video, compares to GT
  2. score_preextracted — skips VLM, uses pre-defined GT and gen stages

Usage:
    # Full test with VLM (needs GPU + model weights)
    python test_reward.py --video /path/to/video.mp4

    # Pre-extracted only (no GPU needed, just sentence-transformers)
    python test_reward.py --skip-vlm

    # Use a specific embed model
    python test_reward.py --skip-vlm --embed-model sentence-transformers/all-mpnet-base-v2
"""

import argparse
import json
from pprint import pprint


def print_result(result, label=""):
    """Pretty-print a MultiProcessRewardResult."""
    sep = "=" * 60
    print(f"\n{sep}")
    if label:
        print(f"  {label}")
        print(sep)
    print(f"  total_reward:     {result.total_reward:.4f}")
    print(f"  process_coverage: {result.process_coverage:.2f}")
    if result.absent_processes:
        print(f"  absent_processes: {result.absent_processes}")
    print()
    for pr in result.process_rewards:
        status = "PRESENT" if pr.present else "ABSENT"
        print(f"  [{pr.process_name}] {status}")
        print(f"    process_reward:    {pr.process_reward:.4f}")
        if pr.present:
            print(f"    alignment_score:   {pr.alignment_score:.4f}")
            print(f"    completeness:      {pr.completeness_score:.4f}")
            print(f"    ordering:          {pr.ordering_score:.4f}")
            print(f"    gt_stages:  {len(pr.gt_stages)}")
            print(f"    gen_stages: {len(pr.gen_stages)}")
            if pr.stage_matches:
                for m in pr.stage_matches:
                    sym = "✓" if m["matched"] else "✗"
                    print(f"      gt[{m['gt_stage_idx']}] → gen[{m['best_gen_idx']}] "
                          f"sim={m['similarity']:.3f} {sym}")
        print()
    print(sep)


# ============================================================================
# Test cases (pre-extracted)
# ============================================================================

# ============================================================================
# Run tests
# ============================================================================

def test_preextracted(reward_model, verbose=True):
    """Test score_preextracted with all synthetic cases."""
    cases = get_test_cases()
    print("\n" + "=" * 70)
    print("  PREEXTRACTED STAGE TESTS (no VLM)")
    print("=" * 70)

    results = {}
    for name, gt, gen, description in cases:
        print(f"\n>>> Case: {name}")
        print(f"    {description}")

        result = reward_model.score_preextracted(gt, gen)
        results[name] = result

        if verbose:
            print_result(result, label=name)
        else:
            absent_str = f" absent={result.absent_processes}" if result.absent_processes else ""
            print(f"    total_reward={result.total_reward:.4f}  "
                  f"coverage={result.process_coverage:.2f}{absent_str}")
            for pr in result.process_rewards:
                if pr.present:
                    print(f"      [{pr.process_name}] reward={pr.process_reward:.3f} "
                          f"align={pr.alignment_score:.3f} "
                          f"complete={pr.completeness_score:.3f} "
                          f"order={pr.ordering_score:.3f}")
                else:
                    print(f"      [{pr.process_name}] ABSENT")

    # Sanity checks
    print("\n" + "-" * 70)
    print("  SANITY CHECKS")
    print("-" * 70)

    checks = [
        ("perfect > one_absent",
         results["perfect_match"].total_reward > results["one_absent"].total_reward),
        ("perfect > wrong_order",
         results["perfect_match"].total_reward > results["wrong_order"].total_reward),
        ("perfect > missing_stages",
         results["perfect_match"].total_reward > results["missing_stages"].total_reward),
        ("one_absent coverage = 0.5",
         results["one_absent"].process_coverage == 0.5),
        ("completely_wrong < missing_stages",
         results["completely_wrong"].total_reward < results["missing_stages"].total_reward),
        ("wrong_order ordering < 1.0",
         all(pr.ordering_score < 1.0 for pr in results["wrong_order"].process_rewards if pr.present)),
        ("perfect ordering = 1.0",
         all(pr.ordering_score == 1.0 for pr in results["perfect_match"].process_rewards if pr.present)),
    ]

    all_pass = True
    for desc, passed in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {desc}")

    return all_pass


def test_vlm(reward_model, video_path, verbose=True):
    """Test full score() with VLM on a real video."""
    print("\n" + "=" * 70)
    print("  VLM EXTRACTION TEST")
    print("=" * 70)

    # Example GT: apple falling into water (2 processes)
    gt_entry = {
        "processes": [
      {
        "process_name": "bowling_ball_collision_scattering",
        "physics_domain": "rigid_body",
        "stages": [
          {
            "stage": 1,
            "name": "impact",
            "description": "The bowling ball collides with the pins, transferring kinetic energy and momentum."
          },
          {
            "stage": 2,
            "name": "deformation",
            "description": "The pins deform upon impact, breaking apart and scattering in various directions."
          },
          {
            "stage": 3,
            "name": "motion",
            "description": "The pins continue to move due to the impulse imparted by the bowling ball, spreading out across the lane."
          }
        ]
      },
      {
        "process_name": "coffee_tipping_spill",
        "physics_domain": "fluid_dynamics",
        "stages": [
          {
            "stage": 1,
            "name": "tipping",
            "description": "The coffee cup's center of gravity shifts, causing it to tip over."
          },
          {
            "stage": 2,
            "name": "spill",
            "description": "The liquid inside the cup loses contact with the cup walls and begins to flow downward."
          },
          {
            "stage": 3,
            "name": "settling",
            "description": "The spilled coffee spreads on the floor, forming a puddle as it slows down and stops moving."
          }
        ]
      }
    ]
    }

    

    caption = "A bowling ball strikes a row of pins, scattering them, while a nearby cup of coffee tips over and spills on the floor."

    print(f"\n  Video: {video_path}")
    print(f"  Caption: {caption}")
    print(f"  GT processes: {[p['process_name'] for p in gt_entry['processes']]}")

    result = reward_model.score(video_path, gt_entry, caption=caption)

    if verbose:
        print_result(result, label="VLM extraction test")
    else:
        print(f"\n  total_reward: {result.total_reward:.4f}")
        print(f"  coverage: {result.process_coverage:.2f}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Test StageAwareReward")
    parser.add_argument("--video", type=str, default=None,
                        help="Path to a video file for VLM extraction test")
    parser.add_argument("--skip-vlm", action="store_true",
                        help="Skip VLM test, only run pre-extracted tests")
    parser.add_argument("--vlm-model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--embed-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--verbose", action="store_true", default=True)
    parser.add_argument("--compact", action="store_true",
                        help="Less verbose output")
    args = parser.parse_args()

    verbose = not args.compact

    from stage_reward_multi import StageAwareReward

    reward_model = StageAwareReward(
        vlm_model_path=args.vlm_model,
        embed_model_name=args.embed_model,
        device=args.device,
    )

    # Pre-extracted tests (always run)

    # VLM test (optional)
    if not args.skip_vlm:
        if args.video:
            test_vlm(reward_model, args.video, verbose=verbose)
        else:
            print("\n  [SKIP] No --video provided, skipping VLM extraction test")
            print("         Run with: python test_reward.py --video /path/to/video.mp4")

    


if __name__ == "__main__":
    main()