# Data

This folder is where the released data should live before pushing:

- `train.jsonl` — the ~50K-prompt multi-principle training set (1–3 concurrent
  physical principles per prompt, equally distributed), with per-principle
  hierarchical stage trees used as pseudo-labels for the local reward
  (`hiphy/rewards/local_reward_multi.py`).
- `multiphybench.jsonl` — the 1,000-prompt **MultiPhyBench** evaluation
  benchmark described in the paper (Sec. 4.1).

These are not included in this pass of the reorganization — the working
directory has many iterative candidates (`multiphysics_100_*`,
`*_second_round`, `*_global_local`, etc.) and picking the exact final files
needs a human call. See `hiphy/data_curation/` for the scripts used to
generate and curate the hierarchical stage trees from raw prompts
(`stage_generator*.py`, `map_prompts_to_stages.py`, `stages_combine.py`).

Once the final files are placed here, update `hiphy/training/train.sh`'s
`--dataset_name` default accordingly.
