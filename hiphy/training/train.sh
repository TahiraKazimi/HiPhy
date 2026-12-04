#!/bin/bash
# ----------------------------------------------------------------------
# Multi-GPU GRPO Training Launch Script
#
# This example exposes 4 GPUs (re-indexed to cuda:0-3 by CUDA_VISIBLE_DEVICES):
#   cuda:0-1 : DeepSpeed training (LLM forward/backward + optimizer)
#   cuda:2   : Video generation (Wan2.1)
#   cuda:3   : Reward scoring (local stage-aware VLM + global HPSv2/VLM judge)
#
# Adjust NUM_TRAIN_GPUS and the --video_gen_device / --reward_device /
# --global_reward_device flags below to match your node. The local and global
# reward models can share a GPU (two 7B VLMs fit on an H200) or be split.
# ----------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES=4,5,6,7

NUM_TRAIN_GPUS=2  # cuda:0-1 (after re-indexing) for training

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
    --reward_device cuda:3 \
    --global_reward_device cuda:3
