"""
Stage-Aware Physics Reward Model (Qwen2.5-VL)
==============================================

Extracts physical stages from generated video via Qwen2.5-VL,
compares against ground-truth stages using embedding similarity,
and computes a multi-component reward.

Usage:
    reward_model = StageAwareReward(
        vlm_model_path="Qwen/Qwen2.5-VL-7B-Instruct",
        embed_model_name="sentence-transformers/all-MiniLM-L6-v2",
    )

    # Full reward with detailed breakdown
    result = reward_model.score(video_path, gt_stages, caption="apple falls into water")
    # result.total_reward, result.alignment_score, etc.

    # Fast scalar reward for GRPO training
    reward = reward_model.score_fast(video_path, gt_stages, caption="apple falls into water")

    # Skip VLM — use pre-extracted stages
    result = reward_model.score_preextracted(gt_stages, gen_stages)
"""

import os
import re
import json
import base64
import tempfile
import torch
import numpy as np
from PIL import Image
from typing import List, Optional, Union, Dict, Tuple
from dataclasses import dataclass, field


# ============================================================================
# Prompts
# ============================================================================

STAGE_EXTRACTION_PROMPT = """Watch this video carefully. Describe the distinct physical stages that occur in chronological order.

For each stage, give:
- A short name (2-4 words, snake_case)
- A description of what physically happens

Respond in this exact JSON format and nothing else:
```json
{{
    "stages": [
        {{"stage": 1, "name": "stage_name", "description": "what physically happens"}},
        {{"stage": 2, "name": "stage_name", "description": "what physically happens"}}
    ]
}}
```"""

STAGE_EXTRACTION_WITH_CONTEXT = """This video is supposed to show: "{caption}"

Watch carefully and describe the distinct physical stages that actually occur in chronological order. Be honest — if an expected stage is missing or wrong, do not fabricate it.

Respond in this exact JSON format and nothing else:
```json
{{
    "stages": [
        {{"stage": 1, "name": "stage_name", "description": "what physically happens"}},
        {{"stage": 2, "name": "stage_name", "description": "what physically happens"}}
    ]
}}
```"""


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class StageRewardResult:
    total_reward: float = 0.0
    alignment_score: float = 0.0
    completeness_score: float = 0.0
    ordering_score: float = 0.0
    gt_stages: List[Dict] = field(default_factory=list)
    gen_stages: List[Dict] = field(default_factory=list)
    stage_matches: List[Dict] = field(default_factory=list)


# ============================================================================
# Main Class
# ============================================================================

class StageAwareReward:

    def __init__(
        self,
        vlm_model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cuda",
        num_frames: int = 8,
        frame_size: int = 384,
        match_threshold: float = 0.68,
        w_align: float = 0.4,
        w_complete: float = 0.35,
        w_order: float = 0.25,
    ):
        self.vlm_model_path = vlm_model_path
        self.embed_model_name = embed_model_name
        self.device = device
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.match_threshold = match_threshold
        self.w_align = w_align
        self.w_complete = w_complete
        self.w_order = w_order

        # Lazy-loaded
        self._vlm = None
        self._vlm_processor = None
        self._embed_model = None

    # ----------------------------------------------------------------
    # Model loading
    # ----------------------------------------------------------------

    def _load_vlm(self):
        if self._vlm is not None:
            return

        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        print(f"Loading VLM: {self.vlm_model_path}...")
        self._vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.vlm_model_path,
            torch_dtype=torch.float16,
            device_map=self.device,
        )
        self._vlm_processor = AutoProcessor.from_pretrained(self.vlm_model_path)
        self._vlm.eval()
        print("VLM loaded.")

    def _load_embed_model(self):
        if self._embed_model is not None:
            return

        from sentence_transformers import SentenceTransformer

        print(f"Loading embedding model: {self.embed_model_name}...")
        self._embed_model = SentenceTransformer(self.embed_model_name, device=self.device)
        print("Embedding model loaded.")

    # ----------------------------------------------------------------
    # Frame extraction
    # ----------------------------------------------------------------

    def _extract_frames(self, video) -> List[Image.Image]:
        """
        Extract uniformly sampled frames as PIL images.

        Args:
            video: str path, torch.Tensor (T,H,W,C) or (B,T,H,W,C), or np.ndarray
        Returns:
            list of PIL images
        """
        if isinstance(video, str):
            return self._extract_frames_from_path(video)

        if isinstance(video, torch.Tensor):
            video = video.detach().cpu().numpy()

        if isinstance(video, np.ndarray):
            if video.ndim == 5:
                video = video[0]  # take first in batch
            if video.max() <= 1.0:
                video = (video * 255).astype(np.uint8)
            else:
                video = video.astype(np.uint8)

            T = video.shape[0]
            indices = np.linspace(0, T - 1, self.num_frames, dtype=int)
            frames = [Image.fromarray(video[i]).resize((self.frame_size, self.frame_size)) for i in indices]
            return frames

        raise TypeError(f"Unsupported video type: {type(video)}")

    def _extract_frames_from_path(self, video_path: str) -> List[Image.Image]:
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, total - 1, self.num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frames.append(Image.fromarray(frame))

        cap.release()
        return frames

    # ----------------------------------------------------------------
    # Stage extraction via Qwen2.5-VL
    # ----------------------------------------------------------------

    def extract_stages(
        self,
        video: Union[str, torch.Tensor, np.ndarray],
        caption: Optional[str] = None,
        max_retries: int = 3,
    ) -> List[Dict]:
        """
        Extract physical stages from video using Qwen2.5-VL.

        Args:
            video: path, tensor, or numpy array
            caption: original prompt (helps ground the VLM)
            max_retries: retry on parse failure

        Returns:
            list of {"stage": int, "name": str, "description": str}
        """
        self._load_vlm()
        frames = self._extract_frames(video)

        if not frames:
            return []

        if caption:
            text_prompt = STAGE_EXTRACTION_WITH_CONTEXT.format(caption=caption)
        else:
            text_prompt = STAGE_EXTRACTION_PROMPT

        # Build Qwen VL message
        content = [{"type": "image", "image": img} for img in frames]
        content.append({"type": "text", "text": text_prompt})
        messages = [{"role": "user", "content": content}]

        text_input = self._vlm_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._vlm_processor(
            text=[text_input], images=frames, padding=True, return_tensors="pt",
        ).to(self._vlm.device)

        for attempt in range(max_retries):
            with torch.no_grad():
                output_ids = self._vlm.generate(
                    **inputs, max_new_tokens=1024, temperature=0.3, do_sample=True,
                )
            generated = output_ids[0][inputs.input_ids.shape[1]:]
            text = self._vlm_processor.decode(generated, skip_special_tokens=True)

            stages = self._parse_stages(text)
            if stages:
                return stages

        return []

    def _parse_stages(self, text: str) -> Optional[List[Dict]]:
        """Parse JSON stages from VLM output."""
        # Try markdown code block
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if json_match:
            raw = json_match.group(1)
        else:
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                raw = json_match.group(0)
            else:
                return None

        # Fix trailing commas
        raw = re.sub(r',\s*([}\]])', r'\1', raw)

        try:
            data = json.loads(raw)
            stages = data.get("stages", [])
            if not stages or not isinstance(stages, list):
                return None
            for s in stages:
                if "name" not in s or "description" not in s:
                    return None
            return stages
        except json.JSONDecodeError:
            return None

    # ----------------------------------------------------------------
    # Embedding
    # ----------------------------------------------------------------

    def _embed_stages(self, stages: List[Dict]) -> np.ndarray:
        """Embed stage descriptions. Returns (N, D) L2-normalized array."""
        self._load_embed_model()
        texts = [
            f"{s['name'].replace('_', ' ')}: {s['description']}"
            for s in stages
        ]
        return np.array(self._embed_model.encode(texts, normalize_embeddings=True))

    # ----------------------------------------------------------------
    # Reward components
    # ----------------------------------------------------------------

    def compute_alignment_dtw(
        self, gt_emb: np.ndarray, gen_emb: np.ndarray
    ) -> Tuple[float, List[Tuple[int, int]]]:
        """
        DTW alignment score. Finds best monotonic alignment between
        GT and generated stages of potentially different lengths.

        Returns (score in [0,1], alignment path).
        """
        N, M = gt_emb.shape[0], gen_emb.shape[0]
        dist = 1.0 - (gt_emb @ gen_emb.T)
        C = np.full((N + 1, M + 1), np.inf)
        C[0, 0] = 0.0
        backtrack = {}

        for i in range(1, N + 1):
            for j in range(1, M + 1):
                candidates = [
                    (C[i - 1, j], (i - 1, j)),
                    (C[i, j - 1], (i, j - 1)),
                    (C[i - 1, j - 1], (i - 1, j - 1)),
                ]
                best_cost, best_prev = min(candidates, key=lambda x: x[0])
                C[i, j] = dist[i - 1, j - 1] + best_cost
                backtrack[(i, j)] = best_prev

        path = []
        i, j = N, M
        while (i, j) != (0, 0):
            if i > 0 and j > 0:
                path.append((i - 1, j - 1))
            prev = backtrack.get((i, j))
            if prev is None:
                break
            i, j = prev
        path.reverse()

        score = 1.0 - min(C[N, M] / max(N, M), 1.0)
        return float(score), path

    def compute_completeness(
        self, gt_emb: np.ndarray, gen_emb: np.ndarray
    ) -> Tuple[float, List[Dict]]:
        """
        Fraction of GT stages with a generated match above threshold.
        Also returns per-stage match details (used by ordering check).
        """
        N, M = gt_emb.shape[0], gen_emb.shape[0]
        if M == 0:
            return 0.0, []

        sim = gt_emb @ gen_emb.T
        matches = []
        matched = 0

        for i in range(N):
            best_j = int(np.argmax(sim[i]))
            best_sim = float(sim[i, best_j])
            is_match = best_sim >= self.match_threshold
            if is_match:
                matched += 1
            matches.append({
                "gt_stage_idx": i,
                "best_gen_idx": best_j,
                "similarity": round(best_sim, 4),
                "matched": is_match,
            })

        return matched / N if N > 0 else 0.0, matches
    def compute_ordering(self, matches: List[Dict]) -> float:
        indices = [m["best_gen_idx"] for m in matches if m["matched"]]
        if not indices:
            return 0.0  # nothing matched → no ordering to reward
        if len(indices) == 1:
            return 1.0  # single match → trivially ordered
        correct = sum(1 for a, b in zip(indices[:-1], indices[1:]) if a < b)
        return correct / (len(indices) - 1)

    # ----------------------------------------------------------------
    # Reward computation
    # ----------------------------------------------------------------

    def _compute_reward(
        self, gt_stages: List[Dict], gen_stages: List[Dict]
    ) -> StageRewardResult:
        """Compute reward from GT and generated stage lists."""
        if not gen_stages:
            return StageRewardResult(gt_stages=gt_stages, gen_stages=[])

        gt_emb = self._embed_stages(gt_stages)
        gen_emb = self._embed_stages(gen_stages)

        alignment, _ = self.compute_alignment_dtw(gt_emb, gen_emb)
        completeness, matches = self.compute_completeness(gt_emb, gen_emb)
        ordering = self.compute_ordering(matches)

        total = (
            self.w_align * alignment
            + self.w_complete * completeness
            + self.w_order * ordering
        )

        return StageRewardResult(
            total_reward=float(np.clip(total, 0.0, 1.0)),
            alignment_score=alignment,
            completeness_score=completeness,
            ordering_score=ordering,
            gt_stages=gt_stages,
            gen_stages=gen_stages,
            stage_matches=matches,
        )

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------

    def score(
        self,
        video: Union[str, torch.Tensor, np.ndarray],
        gt_stages: List[Dict],
        caption: Optional[str] = None,
    ) -> StageRewardResult:
        """
        Full reward: extract stages from video → compare to GT.

        Args:
            video: path, tensor (T,H,W,C) or (B,T,H,W,C), or numpy
            gt_stages: list of {"name": ..., "description": ...}
            caption: original prompt (helps VLM)

        Returns:
            StageRewardResult with total_reward and breakdown
        """
        gen_stages = self.extract_stages(video, caption=caption)
        return self._compute_reward(gt_stages, gen_stages)

    def score_fast(
        self,
        video: Union[str, torch.Tensor, np.ndarray],
        gt_stages: List[Dict],
        caption: Optional[str] = None,
    ) -> float:
        """
        Fast scalar reward for GRPO training. Same as score() but
        returns just the float.
        """
        return self.score(video, gt_stages, caption).total_reward

    def score_preextracted(
        self,
        gt_stages: List[Dict],
        gen_stages: List[Dict],
    ) -> StageRewardResult:
        """
        Compute reward from pre-extracted stages (no VLM inference).
        Use when you already ran stage extraction separately.
        """
        return self._compute_reward(gt_stages, gen_stages)

    def batch_score(
        self,
        videos: List[Union[str, torch.Tensor, np.ndarray]],
        gt_stages_list: List[List[Dict]],
        captions: Optional[List[str]] = None,
    ) -> List[StageRewardResult]:
        """
        Batch reward for GRPO. Processes videos sequentially
        (VLM inference is the bottleneck, not embedding).
        """
        if captions is None:
            captions = [None] * len(videos)

        return [
            self.score(video, gt_stages, caption)
            for video, gt_stages, caption in zip(videos, gt_stages_list, captions)
        ]

    # ----------------------------------------------------------------
    # Device management
    # ----------------------------------------------------------------

    def to_device(self, device: str):
        self.device = device
        if self._vlm is not None:
            self._vlm.to(device)
        if self._embed_model is not None:
            self._embed_model = self._embed_model.to(device)

    def to_cpu(self):
        self.to_device("cpu")
        torch.cuda.empty_cache()