"""
GT Stage Generation for MultiPhysics Prompt Benchmark
======================================================

Given a prompt-based benchmark (no videos), decompose each prompt's
physical processes into ordered stages using an LLM.

Input format (multiphysics_500_v2_prompts.json):
    {
      "benchmark_info": { ... },
      "prompts": [
        {
          "id": 1,
          "prompt": "A wine glass is flicked with a finger and rings while ...",
          "category": "tabletop_physics",
          "processes": ["resonant ringing", "air-pressure topple"],
          "difficulty": "hard"
        },
        ...
      ]
    }

Output (stages.json):
    {
        "1": {
            "prompt": "A wine glass is flicked ...",
            "category": "tabletop_physics",
            "processes_input": ["resonant ringing", "air-pressure topple"],
            "difficulty": "hard",
            "processes": [
                {
                    "process_name": "glass_resonance",
                    "physics_domain": "acoustics",
                    "stages": [
                        {"stage": 1, "name": "finger_impulse", "description": "..."},
                        {"stage": 2, "name": "resonant_ringing", "description": "..."}
                    ]
                },
                ...
            ],
            "num_processes": 2,
            "total_stages": 5
        },
        ...
    }

Usage:
    # Local Qwen2.5-VL (default)
    python generate_stages_from_prompts.py \
        --input multiphysics_500_v2_prompts.json \
        --output stages.json \
        --model_name Qwen/Qwen2.5-VL-7B-Instruct \
        --resume

    # OpenAI-compatible API
    python generate_stages_from_prompts.py \
        --input multiphysics_500_v2_prompts.json \
        --output stages.json \
        --mode api \
        --api_base https://api.openai.com/v1 \
        --api_key $OPENAI_API_KEY \
        --api_model gpt-4o-mini
"""

import os
import json
import argparse
import re
import time
import numpy as np
from typing import Dict, List, Optional
from collections import Counter

DEBUG = False

# ============================================================================
# Prompt Template
# ============================================================================

STAGE_GENERATION_PROMPT = """You are a physics expert analyzing a video. Given the description and physics context below, decompose the video into distinct physical processes, and break down each process into its own ordered stages.

**Video Description:**
{prompt}

**Category:** {category}

**Known Physical Processes:**
{processes}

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
            "physics_domain": "rigid_body | fluid_dynamics | thermodynamics | deformation | optics | acoustics | biological | electromagnetic | multi_domain",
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


# ============================================================================
# Load Dataset
# ============================================================================

def load_dataset(input_path: str) -> List[Dict]:
    """
    Load the MultiPhysics prompt benchmark JSON.
    Handles the {benchmark_info, prompts: [...]} format,
    or a plain list of prompt entries.
    """
    with open(input_path) as f:
        data = json.load(f)

    if isinstance(data, dict):
        if 'prompts' in data:
            entries = data['prompts']
        else:
            entries = next(
                (v for v in data.values() if isinstance(v, list)), []
            )
    elif isinstance(data, list):
        entries = data
    else:
        entries = [data]

    valid = []
    for entry in entries:
        if entry.get('prompt') and entry.get('processes'):
            valid.append(entry)

    print(f"  Loaded {len(entries)} total entries, {len(valid)} valid (have prompt + processes)")
    return valid


def build_prompt_context(entry: Dict) -> Dict[str, str]:
    """Extract prompt variables matching the template placeholders."""
    processes = entry.get('processes', [])
    processes_str = '\n'.join(f"  - {p}" for p in processes)

    return {
        'prompt': entry.get('prompt', ''),
        'category': entry.get('category', 'unknown'),
        'processes': processes_str,
    }


# ============================================================================
# Parse LLM Response
# ============================================================================

def _extract_outermost_json(text: str) -> Optional[str]:
    """Extract the outermost JSON object using brace counting (handles nesting)."""
    start = text.find('{')
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == '\\' and in_string:
            escape = True
            continue
        if c == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return text[start:i+1]
    return None


def parse_stage_response(response_text: str) -> Optional[Dict]:
    """
    Parse JSON from LLM response.
    Expects: {"processes": [{"process_name": ..., "stages": [...]}]}
    Falls back to flat {"stages": [...]} and wraps it.
    """
    # Try ```json ... ``` block first
    json_match = re.search(r'```(?:json)?\s*(.*?)\s*```', response_text, re.DOTALL)
    if json_match:
        text = _extract_outermost_json(json_match.group(1))
    else:
        text = _extract_outermost_json(response_text)

    if not text:
        if DEBUG:
            print(f"  [DEBUG] No JSON object found in response:\n{response_text[:500]}")
        return None

    # Fix trailing commas
    text = re.sub(r',\s*([}\]])', r'\1', text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        if DEBUG:
            print(f"  [DEBUG] JSON decode error: {e}\n  Text: {text[:500]}")
        return None

    # --- Validate the "processes" format ---
    if 'processes' in data and isinstance(data['processes'], list):
        for proc in data['processes']:
            if not isinstance(proc, dict):
                if DEBUG:
                    print(f"  [DEBUG] Process entry is not a dict: {type(proc)}")
                return None
            if 'process_name' not in proc:
                if DEBUG:
                    print(f"  [DEBUG] Process missing 'process_name': {list(proc.keys())}")
                return None
            if 'stages' not in proc or not isinstance(proc['stages'], list):
                if DEBUG:
                    print(f"  [DEBUG] Process '{proc.get('process_name')}' missing 'stages'")
                return None
            for s in proc['stages']:
                if 'name' not in s or 'description' not in s:
                    if DEBUG:
                        print(f"  [DEBUG] Stage missing name/description in process "
                              f"'{proc.get('process_name')}': {s}")
                    return None
        return data

    # --- Fallback: old flat "stages" format (model ignored template) ---
    if 'stages' in data and isinstance(data['stages'], list):
        for s in data['stages']:
            if 'name' not in s or 'description' not in s:
                if DEBUG:
                    print(f"  [DEBUG] Stage missing name/description: {s}")
                return None
        return {
            'processes': [{
                'process_name': 'combined',
                'physics_domain': data.get('physics_domain', 'unknown'),
                'stages': data['stages'],
            }]
        }

    if DEBUG:
        print(f"  [DEBUG] JSON has neither 'processes' nor 'stages' key: {list(data.keys())}")
    return None


# ============================================================================
# Generation Backends
# ============================================================================

def generate_stages_api(
    context: Dict[str, str],
    api_base: str,
    api_key: str,
    model: str,
) -> Optional[Dict]:
    """Generate stages via OpenAI-compatible API."""
    import requests

    prompt = STAGE_GENERATION_PROMPT.format(**context)

    resp = requests.post(
        f"{api_base}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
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


def generate_stages_local(
    context: Dict[str, str],
    model,
    processor,
) -> Optional[Dict]:
    """Generate stages via local Qwen2.5-VL (text-only, no images)."""
    import torch

    prompt = STAGE_GENERATION_PROMPT.format(**context)

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text_input = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text_input],
        images=None,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.3,
            do_sample=True,
        )

    generated = output_ids[0][inputs.input_ids.shape[1]:]
    text = processor.decode(generated, skip_special_tokens=True)
    return parse_stage_response(text)


def load_local_model(model_name: str):
    """Load local Qwen2.5-VL model + processor."""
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
    parser = argparse.ArgumentParser(
        description='Generate GT physical stages from a prompt-based benchmark'
    )

    parser.add_argument('--input', type=str, required=True,
                        help='Path to benchmark JSON (e.g. multiphysics_500_v2_prompts.json)')
    parser.add_argument('--output', type=str, default='stages.json',
                        help='Output path for generated stages')

    parser.add_argument('--mode', type=str, default='local',
                        choices=['local', 'api'],
                        help='local = local Qwen2.5-VL, api = OpenAI-compatible API')

    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-VL-7B-Instruct',
                        help='HuggingFace model name for local mode')
    parser.add_argument('--api_base', type=str, default='https://api.openai.com/v1')
    parser.add_argument('--api_key', type=str, default='')
    parser.add_argument('--api_model', type=str, default='gpt-4o-mini')

    parser.add_argument('--max_retries', type=int, default=3)
    parser.add_argument('--resume', action='store_true',
                        help='Skip already processed prompts in output file')
    parser.add_argument('--category', type=str, default=None,
                        help='Only process prompts from this category')
    parser.add_argument('--debug', action='store_true',
                        help='Print raw LLM output on parse failures')

    args = parser.parse_args()

    global DEBUG
    DEBUG = args.debug

    api_key = args.api_key or os.environ.get('OPENAI_API_KEY', '')

    # Load dataset
    print(f"Loading dataset from {args.input}...")
    entries = load_dataset(args.input)

    if not entries:
        print("No valid entries found. Check your --input path.")
        return

    # Optional category filter
    if args.category:
        entries = [e for e in entries if e.get('category') == args.category]
        print(f"  Filtered to category '{args.category}': {len(entries)} entries")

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
        entry_id = str(entry.get('id', i + 1))
        if entry_id in results:
            print(f"[{i+1}/{total}] SKIP (id={entry_id})")
            continue

        prompt_preview = entry['prompt'][:80] + ('...' if len(entry['prompt']) > 80 else '')
        print(f"[{i+1}/{total}] id={entry_id}: {prompt_preview}")

        context = build_prompt_context(entry)

        # Generate with retries
        stage_data = None
        for attempt in range(args.max_retries):
            try:
                if args.mode == 'api':
                    stage_data = generate_stages_api(
                        context, args.api_base, api_key, args.api_model,
                    )
                elif args.mode == 'local':
                    stage_data = generate_stages_local(
                        context, local_model, local_processor,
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

        # Compute totals
        processes_out = stage_data['processes']
        total_stages = sum(len(p['stages']) for p in processes_out)

        # Store
        results[entry_id] = {
            'prompt': entry['prompt'],
            'category': entry.get('category', ''),
            'processes_input': entry.get('processes', []),
            'difficulty': entry.get('difficulty', ''),
            'processes': processes_out,
            'num_processes': len(processes_out),
            'total_stages': total_stages,
        }
        success += 1

        # Pretty print
        for proc in processes_out:
            stage_names = [s['name'] for s in proc['stages']]
            print(f"  [{proc['process_name']}] ({proc.get('physics_domain', '?')}) "
                  f"{len(stage_names)} stages: {' → '.join(stage_names)}")

        # Save incrementally
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Summary
    print("\n" + "=" * 60)
    print(f"  Done! {success} succeeded, {failed} failed, {len(existing)} skipped")
    print(f"  Output: {args.output}")
    print("=" * 60)

    all_total = [v['total_stages'] for v in results.values() if 'total_stages' in v]
    all_nproc = [v['num_processes'] for v in results.values() if 'num_processes' in v]
    if all_total:
        print(f"\n  Stages/prompt — mean: {np.mean(all_total):.1f}, "
              f"median: {np.median(all_total):.0f}, range: {min(all_total)}-{max(all_total)}")
        print(f"  Processes/prompt — mean: {np.mean(all_nproc):.1f}, "
              f"median: {np.median(all_nproc):.0f}, range: {min(all_nproc)}-{max(all_nproc)}")

        domains = []
        for v in results.values():
            for p in v.get('processes', []):
                if isinstance(p, dict):
                    domains.append(p.get('physics_domain', 'unknown'))
        categories = [v.get('category', '?') for v in results.values()]

        print(f"\n  Physics domains:")
        for d, c in Counter(domains).most_common():
            print(f"    {d}: {c}")
        print(f"\n  Categories:")
        for cat, c in Counter(categories).most_common(10):
            print(f"    {cat}: {c}")

        all_processes = []
        for v in results.values():
            all_processes.extend(v.get('processes_input', []))
        print(f"\n  Unique input processes: {len(set(all_processes))}")
        print(f"  Avg input processes/prompt: "
              f"{np.mean([len(v.get('processes_input', [])) for v in results.values()]):.1f}")


if __name__ == '__main__':
    main()