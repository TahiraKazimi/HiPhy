#!/bin/bash
# ──────────────────────────────────────────────────────────────────────
# Multi-GPU GRPO Training Launch Script
#
# GPU Layout (8x H200 example):
#   GPUs 0-5 : DeepSpeed training (LLM forward/backward + optimizer)
#   GPU 6    : Video generation (Wan2.1)
#   GPU 7    : Reward model (VideoPhyRewardModel / mPLUG-Owl)
#
# Adjust NUM_TRAIN_GPUS and the --video_gen_device / --reward_device
# flags below to match your node.
# ──────────────────────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES=4,5,6,7

NUM_TRAIN_GPUS=2  # GPUs 0-5 for training

# Run from the repository root.
accelerate launch \
    --num_processes $NUM_TRAIN_GPUS \
    --num_machines 1 \
    --mixed_precision bf16 \
    --use_deepspeed \
    --deepspeed_config_file hiphy/training/ds_config_zero2.json \
    -m hiphy.training.train_grpo \
    --model_name_or_path <path/to/sft-checkpoint> \
    --dataset_name data/stages_train_grpo_multi.jsonl \
    --video_gen_device cuda:2 \
    --reward_device cuda:3