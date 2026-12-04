"""
GRPO Training with Hierarchical (per-principle) + Global Physics Reward
======================================================================

Implements the HiPhy training objective (paper Sec. 4.2, Eq. 5-8):

  * Local hierarchical reward R_hier^(i) per physical principle i
        (hiphy/rewards/local_reward_multi.py)
  * Global reward R_global = HPSv2 + physical-commonsense + semantic-alignment
        (hiphy/rewards/global_reward.py)

Each rollout is scored into n + 1 reward streams (n principles + 1 global).
The streams are passed to the trainer as separate reward functions so that each
is normalized independently across the group (Eq. 7); `HierGRPOTrainer` then
combines them as  A_global + (1/sqrt(n)) * sum_i A_hier^(i)  and applies a
batch-level normalization (Eq. 8).

Dataset: stages.json / .jsonl from the data_curation pipeline
    {"prompt": [...chat...], "completion": [{"content": [{"process_name", "stages"}, ...]}]}

Each training step:
  1. GRPO generates completions (text prompts)
  2. VideoGenerator produces videos -> FrameCache
  3. StageAwareReward + GlobalVideoReward score each video

Usage:
    python -m hiphy.training.train_grpo \
        --dataset_name data/stages_train_grpo_multi.jsonl \
        --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
        --exp_name stage_grpo

See hiphy/training/train.sh for a full multi-GPU launch example.
"""

import os
import re
import sys
import torch
import json
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Union, Dict
import wandb
from datasets import Dataset
from transformers import AutoModelForCausalLM
from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser

os.environ["HF_HOME"] = "data/.cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from hiphy.utils.video import VideoGenerator, FrameCache
from hiphy.rewards.local_reward_multi import StageAwareReward
from hiphy.rewards.global_reward import GlobalVideoReward
from hiphy.training.hier_grpo_trainer import HierGRPOTrainer


# Maximum number of concurrent physical principles per prompt. The dataset
# contains 1-3 principles (81-frame videos), so 3 local slots is enough; absent
# slots are reported as NaN and excluded from the per-stream stats and from n.
MAX_PROCESS_SLOTS = 3


# -- Arguments --------------------------------------------------------------

@dataclass
class VideoGenArgs:
    video_model: str = field(default="Wan-AI/Wan2.1-T2V-14B-Diffusers")
    video_init_lora: str = field(default=None)
    video_lora_weight: float = field(default=0.54)
    flow_shift: float = field(default=3.0)
    frame_skip: int = field(default=1)
    v_height: int = field(default=400)
    v_width: int = field(default=400)
    v_frames: int = field(default=81)
    v_guidance_scale: float = field(default=6.0)
    v_inference_steps: int = field(default=35)
    video_gen_device: str = field(default="cuda:4")


@dataclass
class StageRewardArgs:
    vlm_model_path: str = field(default="Qwen/Qwen2.5-VL-7B-Instruct")
    embed_model_name: str = field(default="sentence-transformers/all-MiniLM-L6-v2")
    reward_num_frames: int = field(default=8)
    reward_frame_size: int = field(default=384)
    stage_match_threshold: float = field(default=0.68)
    w_align: float = field(default=0.4)
    w_complete: float = field(default=0.35)
    w_order: float = field(default=0.25)
    w_process_coverage: float = field(default=0.2)
    reward_device: str = field(default="cuda:5")


@dataclass
class GlobalRewardArgs:
    global_vlm_model_path: str = field(default="Qwen/Qwen2.5-VL-7B-Instruct")
    w_hps: float = field(default=0.33)
    w_pc: float = field(default=0.33)
    w_sa: float = field(default=0.33)
    # Defaults to the local reward device; override to split across GPUs.
    global_reward_device: str = field(default="cuda:5")


@dataclass
class ExperimentArgs:
    exp_name: str = field(default="stage_grpo")
    output_root: str = field(default="./checkpoints")


# -- Dataset Loading --------------------------------------------------------

def load_stages_dataset(file_path: str) -> Dataset:
    """
    Load dataset with GT stages.

    JSONL format (primary):
        {
            "prompt": [
                {"role": "system", "content": "..."},
                {"role": "user", "content": "A red marble rolls off..."}
            ],
            "completion": [
                {"role": "assistant", "content": [
                    {"process_name": "marble_fall", "stages": [...]},
                    {"process_name": "water_spill", "stages": [...]}
                ]}
            ]
        }

    Also supports stages.json: {"1": {"prompt": "...", "processes": [...]}}

    Returns HF Dataset with columns:
        prompt      -- chat messages list (passed directly to GRPO)
        gt_stages   -- JSON string of {"processes": [...]}
        num_processes
    """
    if file_path.endswith('.jsonl'):
        raw_entries = []
        with open(file_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_entries.append(json.loads(line))
    else:
        with open(file_path) as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            raw_entries = raw.get('prompts', list(raw.values()))
        elif isinstance(raw, list):
            raw_entries = raw
        else:
            raise ValueError(f"Unexpected format: {type(raw)}")

    records = []
    skipped = 0

    for entry in raw_entries:
        prompt = entry.get('prompt')
        completion = entry.get('completion')

        # -- JSONL chat format --
        # prompt is a list of messages, completion has the stages
        if isinstance(prompt, list) and completion is not None:
            # Extract the user's input text (last user message)
            user_content = ""
            for msg in prompt:
                if msg.get("role") == "user":
                    user_content = msg.get("content", "")

            if not user_content:
                skipped += 1
                continue

            # Extract processes from completion[0]["content"]
            processes = []
            if isinstance(completion, list) and len(completion) > 0:
                content = completion[0].get("content", [])
                if isinstance(content, list):
                    processes = content
                elif isinstance(content, str):
                    # Maybe it's a JSON string
                    try:
                        processes = json.loads(content)
                    except (json.JSONDecodeError, TypeError):
                        pass

            # Validate processes
            valid = [p for p in processes
                     if isinstance(p, dict) and 'process_name' in p and 'stages' in p
                     and isinstance(p['stages'], list) and len(p['stages']) > 0]

            if not valid:
                skipped += 1
                continue

            records.append({
                "prompt": prompt,  # full chat messages list for GRPO
                "gt_stages": json.dumps({"processes": valid}),
                "num_processes": len(valid),
            })
            continue

        # -- Flat format (stages.json) --
        # prompt is a string, processes is a list
        if isinstance(prompt, str):
            processes = entry.get('processes', [])
            valid = [p for p in processes
                     if isinstance(p, dict) and 'process_name' in p and 'stages' in p
                     and isinstance(p['stages'], list) and len(p['stages']) > 0]
            if not prompt or not valid:
                skipped += 1
                continue

            records.append({
                "prompt": [{"role": "user", "content": prompt}],
                "gt_stages": json.dumps({"processes": valid}),
                "num_processes": len(valid),
            })
            continue

        skipped += 1

    print(f"  Dataset: {len(records)} entries with GT stages ({skipped} skipped)")
    return Dataset.from_list(records)


# -- Main -------------------------------------------------------------------

def main():
    parser = TrlParser((
        ScriptArguments, GRPOConfig, ModelConfig,
        VideoGenArgs, StageRewardArgs, GlobalRewardArgs, ExperimentArgs,
    ))
    script_args, training_args, model_args, v_args, sr_args, gr_args, exp_args = \
        parser.parse_args_and_config()

    # Training config
    run_name = f"{exp_args.exp_name}_{datetime.now().strftime('%Y-%m-%d-%H-%M')}"
    training_args.run_name = run_name
    training_args.output_dir = os.path.join(exp_args.output_root, run_name)
    training_args.learning_rate = 2e-7
    training_args.per_device_train_batch_size = 8
    training_args.gradient_accumulation_steps = 2
    training_args.num_generations = 4
    training_args.max_steps = 2000
    training_args.logging_steps = 10
    training_args.save_strategy = "steps"
    training_args.save_steps = 100
    training_args.num_train_epochs = 1
    training_args.bf16 = True
    training_args.report_to = "wandb"

    # Reward streams are normalized independently across the group (Eq. 7);
    # HierGRPOTrainer then combines them with the 1/sqrt(n) local rescaling and
    # batch-level normalization (Eq. 8). `normalize_then_sum` keeps the parent's
    # logged advantages consistent with that objective.
    training_args.multi_objective_aggregation = "normalize_then_sum"
    training_args.reward_weights = [1.0] * (1 + MAX_PROCESS_SLOTS)

    os.environ["WANDB_PROJECT"] = "stage-grpo"

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    train_device = f"cuda:{local_rank}"

    # Dedicated devices for video gen and reward (off the training GPUs)
    vg_device = v_args.video_gen_device
    rw_device = sr_args.reward_device
    gr_device = gr_args.global_reward_device

    # -- Components (only rank 0 loads video gen + reward) --------

    video_generator = None
    stage_reward = None
    global_reward = None
    frame_cache = None

    if local_rank == 0:
        video_generator = VideoGenerator(
            model_id=v_args.video_model,
            device=vg_device,
            lora_checkpoint=v_args.video_init_lora,
            lora_weight=v_args.video_lora_weight,
        )

        stage_reward = StageAwareReward(
            vlm_model_path=sr_args.vlm_model_path,
            embed_model_name=sr_args.embed_model_name,
            device=rw_device,
            num_frames=sr_args.reward_num_frames,
            frame_size=sr_args.reward_frame_size,
            stage_match_threshold=sr_args.stage_match_threshold,
            w_align=sr_args.w_align,
            w_complete=sr_args.w_complete,
            w_order=sr_args.w_order,
            w_process_coverage=sr_args.w_process_coverage,
        )

        global_reward = GlobalVideoReward(
            vlm_model_path=gr_args.global_vlm_model_path,
            device=gr_device,
            w_hps=gr_args.w_hps,
            w_pc=gr_args.w_pc,
            w_sa=gr_args.w_sa,
        )

        frame_cache = FrameCache(video_generator, v_args.frame_skip)

    dataset = load_stages_dataset(script_args.dataset_name)

    # -- Shared helpers -------------------------------------------

    def prepare_gen_kwargs(completions):
        return {
            'prompt': [c[0]["content"] for c in completions],
            'height': v_args.v_height,
            'width': v_args.v_width,
            'frames': v_args.v_frames,
            'guidance_scale': v_args.v_guidance_scale,
            'inference_steps': v_args.v_inference_steps,
        }

    def _captions_from_prompts(prompts):
        captions = []
        for p in prompts:
            user_msg = ""
            for msg in p:
                if msg.get("role") == "user":
                    user_msg = msg.get("content", "")
            captions.append(user_msg)
        return captions

    # -- Reward Functions -----------------------------------------
    #
    # Each rollout is scored into (1 + MAX_PROCESS_SLOTS) reward streams:
    #   column 0            -> global reward R_global
    #   columns 1..SLOTS    -> per-principle local rewards R_hier^(i)
    # Absent local slots return NaN so they are excluded from the per-stream
    # normalization and from n (the principle count) in HierGRPOTrainer.
    #
    # All streams are computed once per GRPO step (rank 0), cached, and
    # broadcast to every rank.

    _reward_cache = {}

    def _compute_all_rewards(prompts, completions, gt_stages):
        import torch.distributed as dist

        B = len(completions)
        cache_key = id(completions)  # unique per GRPO step
        if cache_key in _reward_cache:
            return _reward_cache[cache_key]

        # [B, 1 + MAX_PROCESS_SLOTS] : col 0 global, cols 1.. local (NaN if absent)
        if local_rank == 0:
            video_generator.to_device(vg_device)
            stage_reward.to_device(rw_device)
            global_reward.to_device(gr_device)

            captions = _captions_from_prompts(prompts)
            gen_kwargs = prepare_gen_kwargs(completions)
            frames = frame_cache.get_frames(gen_kwargs)

            rows = []
            log_local = []
            log_global = []
            for i in range(B):
                gt_entry = json.loads(gt_stages[i])

                local_res = stage_reward.score(
                    video=frames[i], gt_entry=gt_entry, caption=captions[i],
                )
                proc_rewards = [pr.process_reward for pr in local_res.process_rewards]

                g = global_reward.score_fast(video=frames[i], caption=captions[i])

                row = [g]
                for s in range(MAX_PROCESS_SLOTS):
                    row.append(proc_rewards[s] if s < len(proc_rewards) else float("nan"))
                rows.append(row)

                log_local.append({pr.process_name: pr.process_reward
                                  for pr in local_res.process_rewards})
                log_global.append(g)

            if wandb.run is not None:
                finite_local = [v for r in rows for v in r[1:]
                                if v == v]  # drop NaN
                log_dict = {
                    "rewards/global_mean": float(np.mean(log_global)),
                    "rewards/local_mean": float(np.mean(finite_local)) if finite_local else 0.0,
                }
                all_names = set()
                for ps in log_local:
                    all_names.update(ps.keys())
                for name in all_names:
                    vals = [ps.get(name, 0.0) for ps in log_local]
                    safe = name.replace(" ", "_").replace("+", "plus")
                    log_dict[f"rewards/proc_{safe}_mean"] = float(np.mean(vals))
                wandb.log(log_dict)

            video_generator.to_cpu()
            stage_reward.to_cpu()
            global_reward.to_cpu()
            torch.cuda.empty_cache()

            rewards_tensor = torch.tensor(rows, dtype=torch.float32, device=train_device)
        else:
            rewards_tensor = torch.zeros(
                B, 1 + MAX_PROCESS_SLOTS, dtype=torch.float32, device=train_device
            )

        dist.broadcast(rewards_tensor, src=0)

        result = {i: rewards_tensor[i].tolist() for i in range(B)}
        _reward_cache.clear()  # keep only the latest step
        _reward_cache[cache_key] = result
        return result

    def _make_reward_func(col_idx: int, name: str):
        def reward_func(prompts, completions, gt_stages, **kwargs) -> List[float]:
            allr = _compute_all_rewards(prompts, completions, gt_stages)
            return [allr[i][col_idx] for i in range(len(completions))]
        reward_func.__name__ = name
        return reward_func

    # Column 0 = global, columns 1..MAX_PROCESS_SLOTS = local principles.
    reward_funcs = [_make_reward_func(0, "global_reward")]
    reward_funcs += [
        _make_reward_func(1 + s, f"local_principle_{s}")
        for s in range(MAX_PROCESS_SLOTS)
    ]

    # -- Model ----------------------------------------------------

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=model_args.torch_dtype,
        device_map=None,
    )

    # -- Trainer --------------------------------------------------

    trainer = HierGRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset,
    )

    trainer.train()


if __name__ == '__main__':
    main()
