# """
# GT Stage Generation for Physics-Aware Video Reward
# ===================================================

# Given a dataset of videos + detailed captions, decompose each into
# ordered physical stages using a VLM.

# Input format (captions.json):
#     {
#         "video_001.mp4": "An apple falls from a tree and splashes into a bucket of water...",
#         "video_002.mp4": "A glass slides off a table and shatters on the floor...",
#         ...
#     }

#     OR a JSONL file (captions.jsonl):
#     {"video": "video_001.mp4", "caption": "An apple falls from a tree..."}
#     {"video": "video_002.mp4", "caption": "A glass slides off a table..."}

# Output (stages.json):
#     {
#         "video_001.mp4": {
#             "caption": "An apple falls from a tree...",
#             "stages": [
#                 {"stage": 1, "name": "free_fall", "description": "The apple detaches from the branch and accelerates downward under gravity"},
#                 {"stage": 2, "name": "water_impact", "description": "The apple strikes the water surface, creating an initial splash crater"},
#                 {"stage": 3, "name": "splash_formation", "description": "Water is displaced outward and upward forming a crown splash pattern"},
#                 {"stage": 4, "name": "submersion", "description": "The apple sinks below the surface as the splash subsides and ripples propagate"}
#             ],
#             "num_stages": 4,
#             "physics_domain": "rigid_body_fluid_interaction"
#         },
#         ...
#     }

# Usage:
#     # Using local Qwen2.5-VL
#     python generate_stages.py \
#         --video_dir /path/to/videos \
#         --captions captions.json \
#         --output stages.json \
#         --mode local \
#         --model_name Qwen/Qwen2.5-VL-7B-Instruct

#     # Using OpenAI-compatible API (e.g., vLLM serving Qwen, or GPT-4o)
#     python generate_stages.py \
#         --video_dir /path/to/videos \
#         --captions captions.json \
#         --output stages.json \
#         --mode api \
#         --api_base http://localhost:8000/v1 \
#         --api_key token-abc123

#     # Caption-only mode (no video frames, just uses the text caption)
#     python generate_stages.py \
#         --captions captions.json \
#         --output stages.json \
#         --mode caption_only
# """

# import os
# import json
# import argparse
# import base64
# import re
# import time
# from typing import Dict, List, Optional, Tuple
# from pathlib import Path


# # ============================================================================
# # Prompt Template
# # ============================================================================

# STAGE_GENERATION_PROMPT = """You are a physics expert analyzing a video. Given the video frames and caption below, decompose the physical process into distinct, ordered stages.

# **Caption:** {caption}

# **Instructions:**
# 1. Identify the distinct physical stages that occur in this video, in chronological order.
# 2. Each stage should represent a physically meaningful transition (not just a visual change).
# 3. Focus on the underlying physics: forces applied, energy transfers, state changes, material interactions.
# 4. Use 3-7 stages (fewer for simple processes, more for complex multi-step ones).
# 5. Each stage name should be a concise identifier (2-4 words, snake_case).
# 6. Each description should specify what physical process is happening and what observable changes occur.
# 7. Also classify the overall physics domain.

# **Respond in this exact JSON format and nothing else:**
# ```json
# {{
#     "stages": [
#         {{"stage": 1, "name": "stage_name", "description": "What physically happens and what is visually observable"}},
#         {{"stage": 2, "name": "stage_name", "description": "..."}},
#     ],
#     "physics_domain": "one of: rigid_body, fluid_dynamics, deformation, thermodynamics, optics, biological, multi_domain"
# }}
# ```"""

# # Simpler prompt for caption-only mode (no video frames)
# CAPTION_ONLY_PROMPT = """You are a physics expert. Given the caption describing a video, decompose the physical process into distinct, ordered stages.

# **Caption:** {caption}

# **Instructions:**
# 1. Identify the distinct physical stages that would occur in this video, in chronological order.
# 2. Each stage should represent a physically meaningful transition — focus on forces, energy transfers, state changes, material interactions.
# 3. Use 3-7 stages (fewer for simple processes, more for complex multi-step ones).
# 4. Each stage name should be a concise identifier (2-4 words, snake_case).
# 5. Each description should specify what physical process is happening and what observable changes occur. Keep the descriptions concise. 
# 6. Also classify the overall physics domain.

# **Respond in this exact JSON format and nothing else:**
# ```json
# {{
#     "stages": [
#         {{"stage": 1, "name": "stage_name", "description": "What physically happens and what is visually observable"}},
#         {{"stage": 2, "name": "stage_name", "description": "..."}},
#     ],
#     "physics_domain": "one of: rigid_body, fluid_dynamics, deformation, thermodynamics, optics, biological, multi_domain"
# }}
# ```"""
# """
# GT Stage Generation for Physics-Aware Video Reward
# ===================================================

# Reads your dataset JSON (list of objects with video_name, captions, 
# physical_annotation, etc.), filters to only videos that exist in your
# directory, and generates ordered physical stages for each.

# Usage:
#     # Caption-only mode (no video frames needed, just text)
#     python generate_stages.py \
#         --video_dir /path/to/videos \
#         --captions dataset.json \
#         --output stages.json \
#         --mode caption_only \
#         --api_base https://api.openai.com/v1 \
#         --api_key $OPENAI_API_KEY \
#         --api_model gpt-4o-mini

#     # With video frames via API (GPT-4o, Qwen via vLLM, etc.)
#     python generate_stages.py \
#         --video_dir /path/to/videos \
#         --captions dataset.json \
#         --output stages.json \
#         --mode api \
#         --api_base https://api.openai.com/v1 \
#         --api_model gpt-4o

#     # Local Qwen2.5-VL
#     python generate_stages.py \
#         --video_dir /path/to/videos \
#         --captions dataset.json \
#         --output stages.json \
#         --mode local
# """

import os
import json
import argparse
import base64
import re
import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import Counter

os.environ["HF_HOME"] = "/data/.cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/data/.cache"
os.environ["TRANSFORMERS_CACHE"] = "/data/.cache"
# ============================================================================
# Prompt Templates
# ============================================================================
STAGE_GENERATION_PROMPT_MULTI = """You are a physics expert analyzing a video. Given the description and physics context below, decompose the video into distinct physical processes, and break down each process into its own ordered stages.

**Video Description:**
{caption}

**Physics Context:**
- Physics law: {phys_law}
- Physical phenomena: {phenomena}

**Instructions:**
1. Identify all distinct physical processes or interacting entities occurring in the video (e.g., "steel_marble_kinematics" and "viscous_honey_displacement").
2. For EACH process, decompose its temporal progression into chronological stages.
3. Stages within a process must represent physically meaningful transitions (e.g., initial state, momentum transfer, deformation, settling).
4. Provide 2-5 stages per process, depending on its complexity. 
5. Each stage name should be a concise identifier (2-4 words, snake_case).
6. The description must specify the observable forces, energy transfers, or material interactions unique to that specific process.

**Respond in this exact JSON format and nothing else:**
```json
{{
    "processes": [
        {{
            "process_name": "identifier_for_process_1",
            "physics_domain": "rigid_body | fluid_dynamics | thermodynamics | deformation | optics | biological",
            "stages": [
                {{"stage": 1, "name": "stage_name", "description": "What physically happens and what is visually observable for this entity"}},
                {{"stage": 2, "name": "stage_name", "description": "..."}}
            ]
        }},
        {{
            "process_name": "identifier_for_process_2",
            "physics_domain": "...",
            "stages": [
                {{"stage": 1, "name": "...", "description": "..."}},
                {{"stage": 2, "name": "...", "description": "..."}}
            ]
        }}
    ]
}}
```"""
# Uses both the caption AND the physics annotations from your dataset
STAGE_GENERATION_PROMPT = """You are a physics expert analyzing a video. Given the description and physics context below, decompose the physical process into distinct, ordered stages.

**Video Description:**
{caption}

**Physics Context:**
- Physics law: {phys_law}
- Physical phenomena: {phenomena}

**Instructions:**
1. Identify the distinct physical stages that occur in this video, in chronological order.
2. Each stage should represent a physically meaningful transition (not just a visual change).
3. Focus on the underlying physics: forces applied, energy transfers, state changes, material interactions.
4. Use 3-7 stages (fewer for simple processes, more for complex multi-step ones).
5. Each stage name should be a concise identifier (2-4 words, snake_case).
6. Each description should specify what physical process is happening and what observable changes occur.

**Respond in this exact JSON format and nothing else:**
```json
{{
    "stages": [
        {{"stage": 1, "name": "stage_name", "description": "What physically happens and what is visually observable"}},
        {{"stage": 2, "name": "stage_name", "description": "..."}}
    ],
    "physics_domain": "one of: rigid_body, fluid_dynamics, deformation, thermodynamics, optics, biological, collision, multi_domain"
}}
```"""

STAGE_GENERATION_PROMPT_WITH_FRAMES = """You are a physics expert analyzing a video. Given the video frames, description, and physics context below, decompose the physical process into distinct, ordered stages.

**Video Description:**
{caption}

**Physics Context:**
- Physics law: {phys_law}
- Physical phenomena: {phenomena}
- Duration: {duration}s

**Instructions:**
1. Look at the video frames and the description carefully.
2. Identify the distinct physical stages that occur, in chronological order.
3. Each stage should represent a physically meaningful transition.
4. Focus on the underlying physics: forces, energy transfers, state changes, material interactions.
5. Use 3-7 stages.
6. Each stage name: concise, 2-4 words, snake_case.
7. Each description: what physical process happens and what is visually observable.

**Respond in this exact JSON format and nothing else:**
```json
{{
    "stages": [
        {{"stage": 1, "name": "stage_name", "description": "What physically happens and what is visually observable"}},
        {{"stage": 2, "name": "stage_name", "description": "..."}}
    ],
    "physics_domain": "one of: rigid_body, fluid_dynamics, deformation, thermodynamics, optics, biological, collision, multi_domain"
}}
```"""


# ============================================================================
# Load & Filter Dataset
# ============================================================================

def load_dataset(captions_path: str, video_dir: str) -> List[Dict]:
    """
    Load your dataset JSON format. Handles:
      - List of objects with video_name, captions, physical_annotation
      - Filters to only entries whose video exists in video_dir
    """
    with open(captions_path) as f:
        data = json.load(f)

    # Handle if it's a dict wrapping a list
    if isinstance(data, dict):
        if any(isinstance(v, list) for v in data.values()):
            data = next(v for v in data.values() if isinstance(v, list))
        else:
            data = list(data.values()) if all(isinstance(v, dict) for v in data.values()) else [data]

    if not isinstance(data, list):
        data = [data]

    # Filter to existing videos
    total = len(data)
    existing_videos = set(os.listdir(video_dir)) if video_dir and os.path.isdir(video_dir) else set()

    filtered = []
    for entry in data:
        video_name = entry.get('video_name') or entry.get('video') or entry.get('filename')
        caption = entry.get('captions') or entry.get('caption') or entry.get('text')

        if not video_name or not caption:
            continue

        if existing_videos and video_name in existing_videos:
            filtered.append(entry)

    print(f"  Dataset: {total} total entries")
    print(f"  Videos in directory: {len(existing_videos)}")
    print(f"  Matched (will process): {len(filtered)}")

    return filtered


def build_prompt_context(entry: Dict) -> Dict[str, str]:
    """Extract prompt variables from a dataset entry."""
    caption = entry.get('captions') or entry.get('caption', '')
    phys = entry.get('physical_annotation', {})

    # Collect physical phenomena from q0-q4
    phenomena_parts = []
    for key in ['q0', 'q1', 'q2', 'q3', 'q4']:
        val = phys.get(key, '')
        if val and val.lower() != 'no':
            phenomena_parts.append(val)
    phenomena = '; '.join(phenomena_parts) if phenomena_parts else 'not specified'

    return {
        'caption': caption,
        'phys_law': phys.get('phys_law', 'not specified'),
        'phenomena': phenomena,
        'duration': str(entry.get('duration', 'unknown')),
    }


# ============================================================================
# Video Frame Extraction
# ============================================================================

def extract_frames_as_base64(
    video_path: str,
    num_frames: int = 8,
    resize: Tuple[int, int] = (384, 384),
) -> List[str]:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = [int(i) for i in np.linspace(0, total - 1, num_frames)]

    frames_b64 = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (resize[1], resize[0]))
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frames_b64.append(base64.b64encode(buf).decode('utf-8'))

    cap.release()
    return frames_b64


# ============================================================================
# Parse VLM Response
# ============================================================================

def parse_stage_response(response_text: str) -> Optional[Dict]:
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
    if json_match:
        text = json_match.group(1)
    else:
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            text = json_match.group(0)
        else:
            return None

    text = re.sub(r',\s*([}\]])', r'\1', text)

    try:
        data = json.loads(text)
        if 'stages' not in data or not isinstance(data['stages'], list):
            return None
        for s in data['stages']:
            if 'name' not in s or 'description' not in s:
                return None
        return data
    except json.JSONDecodeError:
        return None


# ============================================================================
# Generation Backends
# ============================================================================

def generate_stages_caption_only_api(
    context: Dict[str, str],
    api_base: str,
    api_key: str,
    model: str,
) -> Optional[Dict]:
    import requests

    prompt = STAGE_GENERATION_PROMPT.format(**context)

    resp = requests.post(
        f"{api_base}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "temperature": 0.3,
        },
        timeout=60,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    return parse_stage_response(text)


def generate_stages_api_with_frames(
    context: Dict[str, str],
    frames_b64: List[str],
    api_base: str,
    api_key: str,
    model: str,
) -> Optional[Dict]:
    import requests

    prompt = STAGE_GENERATION_PROMPT_WITH_FRAMES.format(**context)

    content = [{"type": "text", "text": prompt}]
    for b64 in frames_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
        })

    resp = requests.post(
        f"{api_base}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1024,
            "temperature": 0.3,
        },
        timeout=120,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    return parse_stage_response(text)


def generate_stages_local(
    context: Dict[str, str],
    frames_b64: List[str],
    model,
    processor,
) -> Optional[Dict]:
    import torch
    from PIL import Image
    import io

    prompt = STAGE_GENERATION_PROMPT_WITH_FRAMES.format(**context)

    content = []
    for b64 in frames_b64:
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]
    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [c["image"] for c in content if c.get("type") == "image"]
    inputs = processor(
        text=[text_input],
        images=images if images else None,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=1024, temperature=0.3, do_sample=True)

    generated = output_ids[0][inputs.input_ids.shape[1]:]
    text = processor.decode(generated, skip_special_tokens=True)
    return parse_stage_response(text)


def load_local_model(model_name: str):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    import torch

    print(f"Loading {model_name}...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name)
    print("Model loaded.")
    return model, processor


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Generate GT physical stages from your dataset')

    parser.add_argument('--video_dir', type=str, required=True,
                        help='Directory containing video files (used to filter existing videos)')
    parser.add_argument('--captions', type=str, required=True,
                        help='Path to dataset JSON file')
    parser.add_argument('--output', type=str, default='stages.json',
                        help='Output path for generated stages')

    parser.add_argument('--mode', type=str, default='caption_only',
                        choices=['local', 'api', 'caption_only'],
                        help='caption_only = text LLM only, api = VLM with frames, local = local Qwen2.5-VL')

    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-VL-7B-Instruct')
    parser.add_argument('--api_base', type=str, default='https://api.openai.com/v1')
    parser.add_argument('--api_key', type=str, default='')
    parser.add_argument('--api_model', type=str, default='gpt-4o-mini')

    parser.add_argument('--num_frames', type=int, default=8)
    parser.add_argument('--frame_size', type=int, default=384)
    parser.add_argument('--max_retries', type=int, default=3)
    parser.add_argument('--resume', action='store_true',
                        help='Skip already processed videos in output file')

    args = parser.parse_args()
    api_key = args.api_key or os.environ.get('OPENAI_API_KEY', '')

    # Load & filter dataset
    print(f"Loading dataset from {args.captions}...")
    entries = load_dataset(args.captions, args.video_dir)

    if not entries:
        print("No matching video-caption pairs found. Check your --video_dir and --captions paths.")
        return

    # Resume support
    existing = {}
    if args.resume and os.path.exists(args.output):
        with open(args.output) as f:
            existing = json.load(f)
        print(f"  Resuming: {len(existing)} already processed")

    # Load local model if needed
    local_model, local_processor = None, None
    if args.mode == 'local':
        local_model, local_processor = load_local_model(args.model_name)

    # Process
    results = dict(existing)
    success, failed = 0, 0
    total = len(entries)

    for i, entry in enumerate(entries):
        video_name = entry.get('video_name') or entry.get('video')
        if video_name in results:
            print(f"[{i+1}/{total}] SKIP: {video_name}")
            continue

        print(f"[{i+1}/{total}] {video_name}")

        context = build_prompt_context(entry)

        # Extract frames if needed
        frames_b64 = []
        if args.mode != 'caption_only':
            video_path = os.path.join(args.video_dir, video_name)
            try:
                frames_b64 = extract_frames_as_base64(
                    video_path, num_frames=args.num_frames,
                    resize=(args.frame_size, args.frame_size),
                )
            except Exception as e:
                print(f"  [ERROR] Frame extraction: {e}")
                failed += 1
                continue

        # Generate with retries
        stage_data = None
        for attempt in range(args.max_retries):
            try:
                if args.mode == 'caption_only':
                    stage_data = generate_stages_caption_only_api(
                        context, args.api_base, api_key, args.api_model,
                    )
                elif args.mode == 'api':
                    stage_data = generate_stages_api_with_frames(
                        context, frames_b64, args.api_base, api_key, args.api_model,
                    )
                elif args.mode == 'local':
                    stage_data = generate_stages_local(
                        context, frames_b64, local_model, local_processor,
                    )

                if stage_data is not None:
                    break
                print(f"  [WARN] Parse failed, retry {attempt+1}/{args.max_retries}")
            except Exception as e:
                print(f"  [ERROR] Attempt {attempt+1}: {e}")
                time.sleep(2 ** attempt)

        if stage_data is None:
            print(f"  [FAIL] Could not generate stages")
            failed += 1
            continue

        # Store — keep original metadata alongside stages
        results[video_name] = {
            'caption': context['caption'],
            'label': entry.get('label', ''),
            'duration': entry.get('duration'),
            'physical_annotation': entry.get('physical_annotation', {}),
            'stages': stage_data['stages'],
            'num_stages': len(stage_data['stages']),
            'physics_domain': stage_data.get('physics_domain', 'unknown'),
        }
        success += 1

        stage_names = [s['name'] for s in stage_data['stages']]
        print(f"  → {len(stage_names)} stages: {' → '.join(stage_names)}")

        # Save incrementally
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Summary
    print("\n" + "=" * 60)
    print(f"  Done! {success} succeeded, {failed} failed, {len(existing)} skipped")
    print(f"  Output: {args.output}")
    print("=" * 60)

    all_n = [v['num_stages'] for v in results.values() if 'num_stages' in v]
    if all_n:
        print(f"\n  Stage count — mean: {np.mean(all_n):.1f}, "
              f"median: {np.median(all_n):.0f}, range: {min(all_n)}-{max(all_n)}")

        domains = [v['physics_domain'] for v in results.values() if 'physics_domain' in v]
        labels = [v.get('label', '?') for v in results.values()]
        print(f"\n  Physics domains:")
        for d, c in Counter(domains).most_common():
            print(f"    {d}: {c}")
        print(f"\n  Labels:")
        for l, c in Counter(labels).most_common(10):
            print(f"    {l}: {c}")


if __name__ == '__main__':
    main()

# # ============================================================================
# # Video Frame Extraction
# # ============================================================================

# def extract_frames_as_base64(
#     video_path: str,
#     num_frames: int = 8,
#     resize: Tuple[int, int] = (384, 384),
# ) -> List[str]:
#     """
#     Extract uniformly sampled frames from video, return as base64 JPEG strings.
#     """
#     import cv2

#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise ValueError(f"Cannot open video: {video_path}")

#     total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     indices = [int(i) for i in __import__('numpy').linspace(0, total - 1, num_frames)]

#     frames_b64 = []
#     for idx in indices:
#         cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
#         ret, frame = cap.read()
#         if not ret:
#             continue
#         frame = cv2.resize(frame, (resize[1], resize[0]))
#         _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
#         frames_b64.append(base64.b64encode(buf).decode('utf-8'))

#     cap.release()
#     return frames_b64


# # ============================================================================
# # Parse VLM Response
# # ============================================================================

# def parse_stage_response(response_text: str) -> Optional[Dict]:
#     """
#     Extract JSON from VLM response, handling markdown code blocks and minor formatting issues.
#     """
#     # Try to find JSON block in markdown
#     json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
#     if json_match:
#         text = json_match.group(1)
#     else:
#         # Try to find raw JSON
#         json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
#         if json_match:
#             text = json_match.group(0)
#         else:
#             return None

#     # Fix trailing commas (common LLM issue)
#     text = re.sub(r',\s*([}\]])', r'\1', text)

#     try:
#         data = json.loads(text)
#         # Validate structure
#         if 'stages' not in data or not isinstance(data['stages'], list):
#             return None
#         for s in data['stages']:
#             if 'name' not in s or 'description' not in s:
#                 return None
#         return data
#     except json.JSONDecodeError:
#         return None


# # ============================================================================
# # Backend: Caption-Only (no VLM, just LLM on text)
# # ============================================================================

# def generate_stages_caption_only_api(
#     caption: str,
#     api_base: str = "https://api.openai.com/v1",
#     api_key: str = "",
#     model: str = "gpt-4o-mini",
# ) -> Optional[Dict]:
#     """Generate stages from caption only using an OpenAI-compatible API."""
#     import requests

#     prompt = CAPTION_ONLY_PROMPT.format(caption=caption)

#     resp = requests.post(
#         f"{api_base}/chat/completions",
#         headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
#         json={
#             "model": model,
#             "messages": [{"role": "user", "content": prompt}],
#             "max_tokens": 1024,
#             "temperature": 0.3,
#         },
#         timeout=60,
#     )
#     resp.raise_for_status()
#     text = resp.json()["choices"][0]["message"]["content"]
#     return parse_stage_response(text)


# # ============================================================================
# # Backend: API-based VLM (OpenAI-compatible, e.g., vLLM, GPT-4o)
# # ============================================================================

# def generate_stages_api(
#     caption: str,
#     frames_b64: List[str],
#     api_base: str = "https://api.openai.com/v1",
#     api_key: str = "",
#     model: str = "gpt-4o",
# ) -> Optional[Dict]:
#     """Generate stages using an OpenAI-compatible vision API."""
#     import requests

#     prompt = STAGE_GENERATION_PROMPT.format(caption=caption)

#     # Build content array with interleaved text + images
#     content = [{"type": "text", "text": prompt}]
#     for i, b64 in enumerate(frames_b64):
#         content.append({
#             "type": "image_url",
#             "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
#         })

#     resp = requests.post(
#         f"{api_base}/chat/completions",
#         headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
#         json={
#             "model": model,
#             "messages": [{"role": "user", "content": content}],
#             "max_tokens": 1024,
#             "temperature": 0.3,
#         },
#         timeout=120,
#     )
#     resp.raise_for_status()
#     text = resp.json()["choices"][0]["message"]["content"]
#     return parse_stage_response(text)


# # ============================================================================
# # Backend: Local Qwen2.5-VL (transformers)
# # ============================================================================

# def load_local_model(model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
#     """Load Qwen2.5-VL locally. Returns (model, processor)."""
#     from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
#     import torch

#     print(f"Loading {model_name}...")
#     model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#         model_name,
#         torch_dtype=torch.float16,
#         device_map="auto",
#     )
#     processor = AutoProcessor.from_pretrained(model_name)
#     print("Model loaded.")
#     return model, processor


# def generate_stages_local(
#     caption: str,
#     frames_b64: List[str],
#     model,
#     processor,
# ) -> Optional[Dict]:
#     """Generate stages using local Qwen2.5-VL."""
#     import torch
#     from PIL import Image
#     import io

#     prompt = STAGE_GENERATION_PROMPT.format(caption=caption)

#     # Build messages in Qwen VL format
#     content = []
#     for b64 in frames_b64:
#         img_bytes = base64.b64decode(b64)
#         img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
#         content.append({"type": "image", "image": img})

#     content.append({"type": "text", "text": prompt})
#     messages = [{"role": "user", "content": content}]

#     text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     # Collect PIL images for the processor
#     images = [c["image"] for c in content if c.get("type") == "image"]
#     inputs = processor(
#         text=[text_input],
#         images=images if images else None,
#         padding=True,
#         return_tensors="pt",
#     ).to(model.device)

#     with torch.no_grad():
#         output_ids = model.generate(**inputs, max_new_tokens=1024, temperature=0.3, do_sample=True)

#     # Decode only the new tokens
#     generated = output_ids[0][inputs.input_ids.shape[1]:]
#     text = processor.decode(generated, skip_special_tokens=True)
#     return parse_stage_response(text)


# # ============================================================================
# # Load Captions
# # ============================================================================

# def load_captions(captions_path: str) -> Dict[str, str]:
#     """
#     Load captions from JSON or JSONL file.

#     JSON format:  {"video_001.mp4": "caption text", ...}
#     JSONL format: {"video": "video_001.mp4", "caption": "caption text"} per line
#     """
#     path = Path(captions_path)

#     if path.suffix == '.jsonl':
#         captions = {}
#         with open(path) as f:
#             for line in f:
#                 line = line.strip()
#                 if not line:
#                     continue
#                 entry = json.loads(line)
#                 # Support multiple key names
#                 vid = entry.get('video') or entry.get('video_path') or entry.get('filename')
#                 cap = entry.get('caption') or entry.get('text') or entry.get('description')
#                 if vid and cap:
#                     captions[vid] = cap
#         return captions

#     elif path.suffix == '.json':
#         with open(path) as f:
#             data = json.load(f)

#         # Handle both flat dict and list-of-dicts
#         if isinstance(data, dict):
#             # Check if it's a flat {filename: caption} dict
#             first_val = next(iter(data.values()), None)
#             if isinstance(first_val, str):
#                 return data
#             # Might be {filename: {caption: "...", ...}}
#             return {k: v['caption'] for k, v in data.items() if 'caption' in v}

#         elif isinstance(data, list):
#             captions = {}
#             for entry in data:
#                 vid = entry.get('video') or entry.get('video_path') or entry.get('filename')
#                 cap = entry.get('caption') or entry.get('text') or entry.get('description')
#                 if vid and cap:
#                     captions[vid] = cap
#             return captions

#     raise ValueError(f"Unsupported captions format: {path.suffix}. Use .json or .jsonl")


# # ============================================================================
# # Main Pipeline
# # ============================================================================

# def main():
#     parser = argparse.ArgumentParser(description='Generate GT physical stages for video-caption pairs')

#     # Data
#     parser.add_argument('--video_dir', type=str, default=None,
#                         help='Directory containing video files (not needed for caption_only mode)')
#     parser.add_argument('--captions', type=str, required=True,
#                         help='Path to captions file (.json or .jsonl)')
#     parser.add_argument('--output', type=str, default='stages.json',
#                         help='Output path for generated stages')

#     # Mode
#     parser.add_argument('--mode', type=str, default='caption_only',
#                         choices=['local', 'api', 'caption_only'],
#                         help='Generation mode: local (Qwen2.5-VL), api (OpenAI-compatible), caption_only (text LLM)')

#     # Model config
#     parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-VL-7B-Instruct',
#                         help='Model name for local mode')
#     parser.add_argument('--api_base', type=str, default='https://api.openai.com/v1',
#                         help='API base URL')
#     parser.add_argument('--api_key', type=str, default='',
#                         help='API key (or set OPENAI_API_KEY env var)')
#     parser.add_argument('--api_model', type=str, default='gpt-4o-mini',
#                         help='Model name for API calls')

#     # Frame extraction
#     parser.add_argument('--num_frames', type=int, default=8,
#                         help='Number of frames to sample per video')
#     parser.add_argument('--frame_size', type=int, default=384,
#                         help='Resize frames to this size')

#     # Processing
#     parser.add_argument('--max_retries', type=int, default=3,
#                         help='Max retries per video on parse failure')
#     parser.add_argument('--resume', action='store_true',
#                         help='Resume from existing output file, skip already processed videos')

#     args = parser.parse_args()

#     # Resolve API key
#     api_key = args.api_key or os.environ.get('OPENAI_API_KEY', '')

#     # Load captions
#     print(f"Loading captions from {args.captions}...")
#     captions = load_captions(args.captions)
#     print(f"  Found {len(captions)} video-caption pairs")

#     # Load existing results for resume
#     existing = {}
#     if args.resume and os.path.exists(args.output):
#         with open(args.output) as f:
#             existing = json.load(f)
#         print(f"  Resuming: {len(existing)} already processed")

#     # Load local model if needed
#     local_model, local_processor = None, None
#     if args.mode == 'local':
#         local_model, local_processor = load_local_model(args.model_name)

#     # Process each video
#     results = dict(existing)
#     total = len(captions)
#     success, failed = 0, 0

#     for i, (video_file, caption) in enumerate(captions.items()):
#         if video_file in results:
#             print(f"[{i+1}/{total}] SKIP (already done): {video_file}")
#             continue

#         print(f"[{i+1}/{total}] Processing: {video_file}")

#         # Extract frames (if not caption_only)
#         frames_b64 = []
#         if args.mode != 'caption_only':
#             if args.video_dir is None:
#                 print("  [ERROR] --video_dir required for local/api mode")
#                 failed += 1
#                 continue

#             video_path = os.path.join(args.video_dir, video_file)
#             if not os.path.exists(video_path):
#                 print(f"  [WARN] Video not found: {video_path}")
#                 failed += 1
#                 continue

#             try:
#                 frames_b64 = extract_frames_as_base64(
#                     video_path,
#                     num_frames=args.num_frames,
#                     resize=(args.frame_size, args.frame_size),
#                 )
#             except Exception as e:
#                 print(f"  [ERROR] Frame extraction failed: {e}")
#                 failed += 1
#                 continue

#         # Generate stages with retries
#         stage_data = None
#         for attempt in range(args.max_retries):
#             try:
#                 if args.mode == 'caption_only':
#                     stage_data = generate_stages_caption_only_api(
#                         caption=caption,
#                         api_base=args.api_base,
#                         api_key=api_key,
#                         model=args.api_model,
#                     )
#                 elif args.mode == 'api':
#                     stage_data = generate_stages_api(
#                         caption=caption,
#                         frames_b64=frames_b64,
#                         api_base=args.api_base,
#                         api_key=api_key,
#                         model=args.api_model,
#                     )
#                 elif args.mode == 'local':
#                     stage_data = generate_stages_local(
#                         caption=caption,
#                         frames_b64=frames_b64,
#                         model=local_model,
#                         processor=local_processor,
#                     )

#                 if stage_data is not None:
#                     break
#                 else:
#                     print(f"  [WARN] Parse failed, retry {attempt+1}/{args.max_retries}")

#             except Exception as e:
#                 print(f"  [ERROR] Attempt {attempt+1} failed: {e}")
#                 time.sleep(2 ** attempt)  # exponential backoff for API

#         if stage_data is None:
#             print(f"  [FAIL] Could not generate stages after {args.max_retries} attempts")
#             failed += 1
#             continue

#         # Store result
#         results[video_file] = {
#             'caption': caption,
#             'stages': stage_data['stages'],
#             'num_stages': len(stage_data['stages']),
#             'physics_domain': stage_data.get('physics_domain', 'unknown'),
#         }
#         success += 1

#         n_stages = len(stage_data['stages'])
#         stage_names = [s['name'] for s in stage_data['stages']]
#         print(f"  → {n_stages} stages: {' → '.join(stage_names)}")

#         # Save incrementally (crash-safe)
#         with open(args.output, 'w') as f:
#             json.dump(results, f, indent=2, ensure_ascii=False)

#     # Final summary
#     print()
#     print("=" * 60)
#     print(f"  Done! {success} succeeded, {failed} failed, {len(existing)} skipped")
#     print(f"  Output: {args.output}")
#     print("=" * 60)

#     # Print stage statistics
#     all_n = [v['num_stages'] for v in results.values() if 'num_stages' in v]
#     if all_n:
#         import numpy as np
#         print(f"\n  Stage count stats:")
#         print(f"    Mean:   {np.mean(all_n):.1f}")
#         print(f"    Median: {np.median(all_n):.0f}")
#         print(f"    Range:  {min(all_n)} - {max(all_n)}")

#         # Physics domain distribution
#         domains = [v['physics_domain'] for v in results.values() if 'physics_domain' in v]
#         from collections import Counter
#         print(f"\n  Physics domains:")
#         for domain, count in Counter(domains).most_common():
#             print(f"    {domain}: {count}")


# if __name__ == '__main__':
#     main()