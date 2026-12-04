"""
Score a video with HPSv2 (human preference).

Samples N frames uniformly, scores each against the caption, returns the average.

Usage:
    python score_hps_video.py \
        --video /path/to/video.mp4 \
        --caption "A red marble rolls off a table" \
        --num_frames 8
"""

import argparse
import os
import tempfile
import cv2
import numpy as np
import hpsv2


def sample_frames(video_path, num_frames=8):
    """Extract uniformly spaced frames, save as temp PNGs."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        raise ValueError(f"Video has 0 frames: {video_path}")

    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    tmp_dir = tempfile.mkdtemp()
    paths = []

    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        path = os.path.join(tmp_dir, f"frame_{i:03d}.png")
        cv2.imwrite(path, frame)
        paths.append(path)

    cap.release()
    return paths, tmp_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="/path/to/data/video_physics/multi_concept/local_sum/050_deformation_plus_rigid_ours_2158790854.mp4")
    parser.add_argument("--caption", default="A metal can is crushed underfoot while a crumpled piece of paper slowly unfolds and partially recovers its shape.")
    parser.add_argument("--num_frames", type=int, default=27)
    args = parser.parse_args()

    print(f"Video:   {args.video}")
    print(f"Caption: {args.caption}")
    print(f"Frames:  {args.num_frames}\n")

    frame_paths, tmp_dir = sample_frames(args.video, args.num_frames)
    print(f"Extracted {len(frame_paths)} frames\n")

    scores = []
    for path in frame_paths:
        result = hpsv2.score(path, args.caption)
        s = float(result[0]) if hasattr(result, '__len__') else float(result)
        scores.append(s)
        print(f"  {os.path.basename(path)}: {s:.4f}")

    # Cleanup
    for p in frame_paths:
        os.remove(p)
    os.rmdir(tmp_dir)

    avg = np.mean(scores)
    print(f"\nHPSv2 Score (avg over {len(scores)} frames): {avg:.4f}")
    print(f"  min: {min(scores):.4f}  max: {max(scores):.4f}")


if __name__ == "__main__":
    main()