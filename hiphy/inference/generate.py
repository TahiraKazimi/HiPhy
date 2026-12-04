"""
expand_and_generate.py

End-to-end pipeline:
  1. Load prompts from a JSON file (MultiPhysics-100 format or plain list)
  2. Expand each prompt once using a fine-tuned Qwen LLM
  3. Generate one video per expanded prompt using Wan2.1-T2V-14B

Usage (single GPU):
    python expand_and_generate.py

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=4 expand_and_generate.py
"""

import glob
import json
import os
import random
import sys

import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video
from transformers import pipeline as hf_pipeline

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from hiphy.data_curation.system_prompt import system_prompt

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

LLM_MODEL_PATH  = "/path/to/data/grpo-weights/checkpoint_100_global_local/checkpoint-100"
VIDEO_MODEL_ID  = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
INPUT_JSON      = "/path/to/home/physRL/scripts/three_concept/three_concept_candidate.json"
SAVE_DIR        = "/path/to/data/results/multi_three_concept_qual"

HEIGHT              = 480
WIDTH               = 832
NUM_FRAMES          = 81
GUIDANCE_SCALE      = 6
NUM_INFERENCE_STEPS = 40
FPS                 = 16

NEGATIVE_PROMPT = (
    "blurry, soft focus, out of focus, low quality, worst quality, low resolution, "
    "pixelated, jpeg artifacts, grainy, noisy, watermark, text, static, overexposed, "
    "underexposed, bad anatomy, deformed, disfigured, amateur, poorly drawn"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_prompts(path: str) -> list[str]:
    with open(path) as f:
        raw = json.load(f)
    if isinstance(raw, list):
        # plain list of strings or dicts with "prompt" key
        return [p["prompt"] if isinstance(p, dict) else p for p in raw]
    elif isinstance(raw, dict) and "prompts" in raw:
        return [entry["prompt"] for entry in raw["prompts"]]
    raise ValueError(f"Unrecognised JSON format in {path}")


def expand_prompt(llm, prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": prompt},
    ]
    out = llm(
        messages,
        max_new_tokens=512,
        min_new_tokens=1,
        do_sample=True,
        temperature=0.8,
        pad_token_id=llm.tokenizer.eos_token_id,
    )
    return out[0]["generated_text"][-1]["content"].strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Multi-GPU setup (falls back to single GPU gracefully)
    rank       = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device     = f"cuda:{rank}"
    torch.cuda.set_device(device)

    os.makedirs(SAVE_DIR, exist_ok=True)

    # --- Load prompts and shard across GPUs ---
    all_prompts = load_prompts(INPUT_JSON)
    my_prompts  = all_prompts[rank::world_size]
    print(f"[rank {rank}] {len(my_prompts)} prompts (of {len(all_prompts)} total)")

    # --- Load LLM for prompt expansion ---
    print(f"[rank {rank}] Loading LLM...")
    llm = hf_pipeline(
        "text-generation",
        model=LLM_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device=device,          # pin to this rank's GPU
    )
    llm.tokenizer.padding_side = "left"
    if llm.tokenizer.pad_token_id is None:
        llm.tokenizer.pad_token_id = llm.tokenizer.eos_token_id

    # --- Load video model ---
    print(f"[rank {rank}] Loading video model...")
    vae  = AutoencoderKLWan.from_pretrained(VIDEO_MODEL_ID, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(VIDEO_MODEL_ID, vae=vae, torch_dtype=torch.bfloat16)
    pipe.to(device)

    # --- Run pipeline ---
    for original_prompt in my_prompts:
        safe_name  = original_prompt.replace(" ", "_")[:120]   # cap filename length
        seed       = random.randint(0, 2**32 - 1)
        video_path = os.path.join(SAVE_DIR, f"{safe_name}_{seed}.mp4")

        if os.path.exists(video_path):
            print(f"[rank {rank}] Skipping (exists): {video_path}")
            continue

        # 1. Expand
        print(f"[rank {rank}] Expanding: {original_prompt[:80]}")
        expanded = expand_prompt(llm, original_prompt)
        print(f"[rank {rank}] Expanded : {expanded[:120]}")

        # 2. Generate
        print(f"[rank {rank}] Generating video (seed={seed})...")
        with torch.inference_mode():
            frames = pipe(
                prompt=expanded,
                negative_prompt=NEGATIVE_PROMPT,
                height=HEIGHT,
                width=WIDTH,
                num_frames=NUM_FRAMES,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=torch.Generator(device=device).manual_seed(seed),
            ).frames[0]

        export_to_video(frames, video_path, fps=FPS)
        print(f"[rank {rank}] Saved: {video_path}")

    print(f"[rank {rank}] Done.")


if __name__ == "__main__":
    main()