"""
Global Video Reward Model — HPSv2 + VLM-as-Judge
=================================================

Mirrors the StageAwareReward (local reward) interface so both can be
used interchangeably in the GRPO training loop.

Components:
    - HPSv2:  frame-averaged aesthetic/preference score
    - PC:     physical commonsense (Qwen2.5-VL judge, 1–10)
    - SA:     semantic alignment  (Qwen2.5-VL judge, 1–10)

Usage:
    reward_model = GlobalVideoReward(
        vlm_model_path="Qwen/Qwen2.5-VL-7B-Instruct",
    )

    # Full reward with component breakdown
    result = reward_model.score(video, caption="...")
    # result.total_reward, result.hps_raw, result.pc_raw, result.sa_raw, ...

    # Fast scalar for GRPO
    reward = reward_model.score_fast(video, caption="...")

    # Batch scoring
    rewards = reward_model.batch_score_fast(videos, captions)
"""

import os
import re
import tempfile
import torch
import numpy as np
from typing import List, Optional, Union
from dataclasses import dataclass, field


# ============================================================================
# Prompts
# ============================================================================

PC_PROMPT = """\
Watch this video and assess the overall physical plausibility of what is shown.

Focus on the PRIMARY physical process — does the main action follow common-sense physics? For example:
- Do objects move consistently with real-world physics?
- Are there physically impossible events?
- Do liquids flow and spread naturally?
- Are contact interactions realistic?
- Is cause and effect in the right order?

Rate the video on a scale from 1 to 2, where 2 means fully plausible
real-world physics and 1 means severe violations.

Reply with ONLY a single integer, nothing else."""

SA_PROMPT = """\
Watch this video carefully and evaluate whether it accurately depicts the following:

Caption: "{caption}"

Consider:
- Does the video show the described action or event?
- Are the described objects/entities present?
- Does the sequence of events match the caption?

Rate the alignment on a scale from 1 to 2, where 2 means perfect match
and 1 means no relation to the caption.

Reply with ONLY a single integer, nothing else."""


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class GlobalRewardResult:
    """Reward result for a single video — mirrors ProcessRewardResult style."""
    total_reward: float = 0.0       # final combined reward in [0, 1]

    # HPSv2 aesthetic score
    hps_raw: float = 0.0            # mean HPSv2 across sampled frames
    hps_norm: float = 0.0           # normalized to [0, 1]
    hps_per_frame: List[float] = field(default_factory=list)

    # Physical commonsense (VLM judge)
    pc_raw: float = 0.0             # integer score (1–10)
    pc_norm: float = 0.0            # normalized to [0, 1]
    pc_response: str = ""           # raw VLM output (for debugging)

    # Semantic alignment (VLM judge)
    sa_raw: float = 0.0             # integer score (1–10)
    sa_norm: float = 0.0            # normalized to [0, 1]
    sa_response: str = ""           # raw VLM output (for debugging)


@dataclass
class GlobalBatchRewardResult:
    """Aggregate reward across a batch of videos — mirrors MultiProcessRewardResult."""
    mean_reward: float = 0.0
    video_rewards: List[GlobalRewardResult] = field(default_factory=list)


# ============================================================================
# Main Class
# ============================================================================

class GlobalVideoReward:

    def __init__(
        self,
        vlm_model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda",
        dtype: str = "bfloat16",
        # HPSv2 settings
        num_frames: int = 8,
        hps_range: tuple = (0.20, 0.34),
        # VLM settings
        vlm_max_pixels: int = 480 * 720,
        vlm_fps: int = 8,
        # Reward weights
        w_hps: float = 0.30,
        w_pc: float = 0.35,
        w_sa: float = 0.35,
    ):
        self.vlm_model_path = vlm_model_path
        self.device = device
        self.dtype = dtype
        self.num_frames = num_frames
        self.hps_min, self.hps_max = hps_range
        self.vlm_max_pixels = vlm_max_pixels
        self.vlm_fps = vlm_fps
        self.w_hps = w_hps
        self.w_pc = w_pc
        self.w_sa = w_sa

        # Lazy-loaded models (mirrors StageAwareReward pattern)
        self._vlm = None
        self._vlm_processor = None

    # ----------------------------------------------------------------
    # Model loading (lazy, mirrors StageAwareReward._load_vlm)
    # ----------------------------------------------------------------

    def _load_vlm(self):
        if self._vlm is not None:
            return
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        print(f"Loading VLM: {self.vlm_model_path}...")
        self._vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.vlm_model_path,
            torch_dtype=getattr(torch, self.dtype),
            device_map=self.device,
        ).eval()
        self._vlm_processor = AutoProcessor.from_pretrained(self.vlm_model_path)
        print("VLM loaded.")

    # ----------------------------------------------------------------
    # Frame extraction (for HPSv2)
    # ----------------------------------------------------------------

    @staticmethod
    def _sample_frames_to_disk(video_path: str, num_frames: int) -> List[str]:
        """Extract uniformly-spaced frames as temp PNGs for HPSv2."""
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total == 0:
            raise ValueError(f"Video has 0 frames: {video_path}")

        indices = np.linspace(0, total - 1, num_frames, dtype=int)
        tmp_dir = tempfile.mkdtemp(prefix="hps_frames_")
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
        return paths

    @staticmethod
    def _cleanup_frames(frame_paths: List[str]):
        """Remove temp frame files."""
        for p in frame_paths:
            if os.path.exists(p):
                os.remove(p)
        if frame_paths:
            d = os.path.dirname(frame_paths[0])
            if os.path.isdir(d):
                os.rmdir(d)

    # ----------------------------------------------------------------
    # HPSv2 scoring
    # ----------------------------------------------------------------

    def _score_hps(self, video_path: str, caption: str) -> tuple:
        """
        Return (mean_score, per_frame_scores) for HPSv2.
        """
        import hpsv2

        frame_paths = self._sample_frames_to_disk(video_path, self.num_frames)
        scores = []
        for path in frame_paths:
            result = hpsv2.score(path, caption)
            s = float(result[0]) if hasattr(result, "__len__") else float(result)
            scores.append(s)

        self._cleanup_frames(frame_paths)
        mean = float(np.mean(scores)) if scores else 0.0
        return mean, scores

    # ----------------------------------------------------------------
    # VLM-as-judge scoring (mirrors qwen_one_vid.py query function)
    # ----------------------------------------------------------------

    def _vlm_query(self, video_path: str, prompt: str) -> str:
        """Send a single video + prompt to Qwen2.5-VL, return raw text."""
        self._load_vlm()
        from qwen_vl_utils import process_vision_info

        messages = [{
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": f"file://{os.path.abspath(video_path)}",
                    "max_pixels": self.vlm_max_pixels,
                    "fps": self.vlm_fps,
                },
                {"type": "text", "text": prompt},
            ],
        }]

        text_input = self._vlm_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._vlm_processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self._vlm.device)

        with torch.no_grad():
            out = self._vlm.generate(
                **inputs, max_new_tokens=16, do_sample=False,
            )

        generated = out[:, inputs.input_ids.shape[1]:]
        return self._vlm_processor.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()

    @staticmethod
    def _parse_integer(response: str, default: int = 1, max_val: int = 10) -> int:
        """Extract first integer from VLM response, clamp to [1, max_val]."""
        match = re.search(r"\b(\d{1,2})\b", response)
        if match:
            val = int(match.group(1))
            return max(1, min(val, max_val))
        return default

    def _score_pc(self, video_path: str) -> tuple:
        """Physical commonsense score. Returns (int_score, raw_response)."""
        raw = self._vlm_query(video_path, PC_PROMPT)
        return float(self._parse_integer(raw, default=1)), raw

    def _score_sa(self, video_path: str, caption: str) -> tuple:
        """Semantic alignment score. Returns (int_score, raw_response)."""
        raw = self._vlm_query(video_path, SA_PROMPT.format(caption=caption))
        return float(self._parse_integer(raw, default=1)), raw

    # ----------------------------------------------------------------
    # Normalization helpers
    # ----------------------------------------------------------------

    def _norm_hps(self, raw: float) -> float:
        """Normalize HPSv2 score to [0, 1] via clamped linear scaling."""
        return float(np.clip(
            (raw - self.hps_min) / (self.hps_max - self.hps_min + 1e-8),
            0.0, 1.0,
        ))

    @staticmethod
    def _norm_vlm(raw: float, scale: int = 2) -> float:
        """Normalize VLM integer score (1–N) to [0, 1]."""
        return (raw - 1.0) / (scale - 1.0)

    # ----------------------------------------------------------------
    # Public API (mirrors StageAwareReward interface)
    # ----------------------------------------------------------------

    def score(
        self,
        video: Union[str, torch.Tensor, np.ndarray],
        caption: str = "",
    ) -> GlobalRewardResult:
        """
        Full global reward with component breakdown.

        Args:
            video: video file path (str), tensor, or numpy array.
                   For tensor/ndarray, a temp file is written for HPSv2.
            caption: text prompt for SA and HPSv2.

        Returns:
            GlobalRewardResult with total_reward and all sub-scores.
        """
        # Handle non-path inputs: write to temp file
        video_path = self._ensure_video_path(video)

        # Score each component
        hps_raw, hps_per_frame = self._score_hps(video_path, caption)
        pc_raw, pc_response = self._score_pc(video_path)
        sa_raw, sa_response = self._score_sa(video_path, caption)

        # Normalize to [0, 1]
        hps_norm = self._norm_hps(hps_raw)
        pc_norm = self._norm_vlm(pc_raw)
        sa_norm = self._norm_vlm(sa_raw)

        # Weighted combination
        total = (
            self.w_hps * hps_norm
            + self.w_pc * pc_norm
            + self.w_sa * sa_norm
        )

        return GlobalRewardResult(
            total_reward=float(np.clip(total, 0.0, 1.0)),
            hps_raw=hps_raw,
            hps_norm=hps_norm,
            hps_per_frame=hps_per_frame,
            pc_raw=pc_raw,
            pc_norm=pc_norm,
            pc_response=pc_response,
            sa_raw=sa_raw,
            sa_norm=sa_norm,
            sa_response=sa_response,
        )

    def score_fast(
        self,
        video: Union[str, torch.Tensor, np.ndarray],
        caption: str = "",
    ) -> float:
        """Fast scalar reward for GRPO training."""
        return self.score(video, caption).total_reward

    def batch_score(
        self,
        videos: List[Union[str, torch.Tensor, np.ndarray]],
        captions: Optional[List[str]] = None,
    ) -> GlobalBatchRewardResult:
        """Batch reward with full breakdown."""
        if captions is None:
            captions = [""] * len(videos)
        assert len(videos) == len(captions)

        results = [
            self.score(video, caption)
            for video, caption in zip(videos, captions)
        ]
        mean_r = float(np.mean([r.total_reward for r in results])) if results else 0.0

        return GlobalBatchRewardResult(
            mean_reward=mean_r,
            video_rewards=results,
        )

    def batch_score_fast(
        self,
        videos: List[Union[str, torch.Tensor, np.ndarray]],
        captions: Optional[List[str]] = None,
    ) -> List[float]:
        """Batch scalar rewards for GRPO."""
        return [r.total_reward for r in self.batch_score(videos, captions).video_rewards]

    # ----------------------------------------------------------------
    # Video path handling (tensor/ndarray → temp file)
    # ----------------------------------------------------------------

    @staticmethod
    def _ensure_video_path(video: Union[str, torch.Tensor, np.ndarray]) -> str:
        """
        If video is already a path, return it.
        If tensor/ndarray, write to a temp mp4 and return the path.
        """
        if isinstance(video, str):
            return video

        # Convert tensor → numpy
        if isinstance(video, torch.Tensor):
            video = video.detach().cpu().numpy()

        if isinstance(video, np.ndarray):
            import cv2
            if video.ndim == 5:
                video = video[0]  # (B,T,H,W,C) → (T,H,W,C)
            if video.max() <= 1.0:
                video = (video * 255).astype(np.uint8)
            else:
                video = video.astype(np.uint8)

            tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            T, H, W, C = video.shape
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(tmp.name, fourcc, 8, (W, H))
            for t in range(T):
                frame = cv2.cvtColor(video[t], cv2.COLOR_RGB2BGR)
                writer.write(frame)
            writer.release()
            return tmp.name

        raise TypeError(f"Unsupported video type: {type(video)}")

    # ----------------------------------------------------------------
    # Device management (mirrors StageAwareReward)
    # ----------------------------------------------------------------

    def to_device(self, device: str):
        self.device = device
        if self._vlm is not None:
            self._vlm.to(device)

    def to_cpu(self):
        self.to_device("cpu")
        torch.cuda.empty_cache()


# ============================================================================
# Combined reward: local (StageAwareReward) + global (GlobalVideoReward)
# ============================================================================

def combined_reward(
    local_process_scores: List[float],
    global_result: GlobalRewardResult,
    alpha: float = 0.4,
    tau: float = 2.0,
) -> float:
    """
    Combine local process scores with the global reward using the
    soft-min (log-sum-exp) aggregation.

        R = alpha * G + (1 - alpha) * softmin(local_scores, tau)

    Args:
        local_process_scores: per-process rewards from StageAwareReward
                              (e.g. [pr.process_reward for pr in result.process_rewards])
        global_result:        GlobalRewardResult from this class
        alpha:                weight for global vs local (0 = all local, 1 = all global)
        tau:                  soft-min temperature (higher = stricter, closer to min)

    Returns:
        Combined scalar reward in [0, 1].
    """
    L = np.array(local_process_scores, dtype=np.float64)

    # Soft-min: -1/tau * log( mean( exp(-tau * L_i) ) )
    softmin = (-1.0 / tau) * np.log(np.mean(np.exp(-tau * L)) + 1e-12)

    return float(np.clip(
        alpha * global_result.total_reward + (1.0 - alpha) * softmin,
        0.0, 1.0,
    ))


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    VIDEO = "/path/to/data/video_physics/multi_concept/local_sum/050_deformation_plus_rigid_ours_2158790854.mp4"
    # VIDEO = "/path/to/data/video_physics/multi_concept/pnp/050.mp4"
    CAPTION = "A metal can is crushed underfoot while a crumpled piece of paper slowly unfolds and partially recovers its shape."

    # ── Global reward ──
    global_reward = GlobalVideoReward(
        vlm_model_path="Qwen/Qwen2.5-VL-7B-Instruct",
        w_hps=0.30,
        w_pc=0.35,
        w_sa=0.35,
    )

    g = global_reward.score(VIDEO, caption=CAPTION)
    print(f"Global reward: {g.total_reward:.4f}")
    print(f"  HPSv2:  {g.hps_raw:.4f} → {g.hps_norm:.3f}")
    print(f"  PC:     {g.pc_raw:.0f}/10  → {g.pc_norm:.3f}  (raw: {g.pc_response!r})")
    print(f"  SA:     {g.sa_raw:.0f}/10  → {g.sa_norm:.3f}  (raw: {g.sa_response!r})")

    # ── Combined with local scores (from StageAwareReward) ──
    # Example: 2 processes, each scored by StageAwareReward
    local_scores = [0.75, 0.60]
    final = combined_reward(local_scores, g, alpha=0.5, tau=2.0)
    print(f"\nFinal combined reward: {final:.4f}")
    print(f"  Local soft-min(tau=2): {(-1/2)*np.log(np.mean(np.exp(-2*np.array(local_scores)))):.4f}")
    print(f"  Global:                {g.total_reward:.4f}")

    # ── Batch scoring ──
    # rewards = global_reward.batch_score_fast([VIDEO, VIDEO], [CAPTION, CAPTION])
    # print(f"Batch rewards: {rewards}")