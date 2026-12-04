# Data

> **TODO — not yet released.** The dataset files are not included yet.

## Release checklist

- [ ] `train.jsonl` — the ~50K-prompt multi-principle training set (1–3
      concurrent physical principles per prompt, equally distributed), with
      per-principle hierarchical stage trees used as pseudo-labels for the
      local reward (`hiphy/rewards/local_reward_multi.py`).
- [ ] `multiphybench.jsonl` — the 1,000-prompt **MultiPhyBench** evaluation
      benchmark described in the paper (Sec. 4.1).
- [ ] Update `hiphy/training/train.sh`'s `--dataset_name` default to point at
      the final `train.jsonl` once it is placed here.

## Notes

The working directory has many iterative candidates (`multiphysics_100_*`,
`*_second_round`, `*_global_local`, etc.); picking the exact final files is a
manual step. See `hiphy/data_curation/` for the scripts used to generate and
curate the hierarchical stage trees from raw prompts (`stage_generator*.py`,
`map_prompts_to_stages.py`, `stages_combine.py`).
