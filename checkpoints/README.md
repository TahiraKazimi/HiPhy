# Checkpoints

Trained checkpoints are added separately (not part of this reorganization
pass). Expected layout:

```
checkpoints/
├── sft/               # supervised fine-tuned policy (hiphy/training/sft.py)
└── grpo/               # GRPO-trained policy (hiphy/training/train_grpo.py)
```

Point `--model_name_or_path` in `hiphy/training/train.sh` /
`hiphy/inference/*` at the relevant checkpoint directory once added.
