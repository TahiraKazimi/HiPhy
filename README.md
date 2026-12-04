# HiPhy: Hierarchical Alignment for Physically-Plausible Multi-Principle Video Generation

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://HiPhy.github.io)

Official code for **HiPhy**, a reinforcement-learning framework that
post-trains text-to-video diffusion models (e.g. Wan2.1) to jointly respect
*multiple, concurrent* physical principles in a single generated video (e.g.
"a balloon floats upward while steam rises from a pot"), rather than
depicting only one principle correctly and dropping or garbling the rest.

HiPhy decomposes each physical principle in a prompt into a temporally
ordered tree of sub-stages and optimizes a **local, per-principle
hierarchical reward** (alignment / completeness / ordering of the observed
stages against the reference tree) jointly with a **global reward** (visual
preference, physical commonsense, and semantic alignment) using GRPO.

Tahira Kazimi, Shubhankar Borse, Munawar Hayat, Fatih Porikli, Pinar Yanardag
— NeurIPS 2026

## Repository layout

```
hiphy/
├── training/         # SFT + GRPO training entry points
│   ├── sft.py
│   ├── train_grpo.py
│   ├── train.sh
│   └── ds_config_zero2.json
├── rewards/           # Local hierarchical reward (Eq. 3–5) and global reward (Eq. 6)
│   ├── local_reward.py          # single-principle / depth-1 special case
│   ├── local_reward_multi.py    # multi-principle hierarchical reward (R_hier)
│   ├── global_reward.py         # HPSv2 + VLM-judge physical commonsense + semantic alignment (R_global)
│   ├── videophy_reward.py
│   └── hps_utils.py
├── data_curation/      # Building the hierarchical prompt/stage-tree dataset
│   ├── stage_generator.py / _2proc.py / _3proc.py
│   ├── stage_generator_prompt.py
│   ├── map_prompts_to_stages.py
│   ├── stages_combine.py
│   └── system_prompt.py
├── inference/           # Generating videos with a trained policy / baseline
│   ├── generate.py
│   ├── inference_llm.py / inference_llm_multi.py
│   └── wan_baseline_inference.py
└── utils/               # Video I/O, dataset download helpers

data/            # (empty here — see data/README.md)
checkpoints/     # (empty here — see checkpoints/README.md)
```

## Setup

```bash
conda env create -f environment.yml
conda activate hiphy
```

(`environment.yml` installs `requirements.txt` via pip.)

`environment_full.yml` is the exact `conda env export` of the original
training environment (full conda + pip dependency graph, exact build
strings), kept for bit-for-bit reproducibility if `environment.yml` /
`requirements.txt` ever drift or fail to resolve.

## Data

`data/` is a placeholder — see [`data/README.md`](data/README.md). It should
contain the ~50K-prompt multi-principle training set and the 1K-prompt
**MultiPhyBench** evaluation benchmark described in the paper. Use the
scripts in `hiphy/data_curation/` to regenerate/curate hierarchical stage
trees from your own prompt set.

## Checkpoints

`checkpoints/` is a placeholder — see [`checkpoints/README.md`](checkpoints/README.md).

## Training

```bash
# 1) Supervised fine-tuning (50 iterations)
python -m hiphy.training.sft

# 2) GRPO training with the hierarchical + global reward
bash hiphy/training/train.sh
```

`hiphy/training/train.sh` is configured for an 8x H200 node (DeepSpeed
ZeRO-2 for the LLM policy, one GPU for video generation, one for reward
scoring) — adjust `CUDA_VISIBLE_DEVICES`, `NUM_TRAIN_GPUS`, and the
`--video_gen_device` / `--reward_device` flags to match your hardware.

## Inference

```bash
python -m hiphy.inference.generate
```

## Citation

```bibtex
@inproceedings{kazimi2026hiphy,
  title     = {HiPhy: Hierarchical Alignment for Physically-Plausible Multi-Principle Video Generation},
  author    = {Kazimi, Tahira and Borse, Shubhankar and Hayat, Munawar and Porikli, Fatih and Yanardag, Pinar},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

TODO — add a license file before making this repository public.
