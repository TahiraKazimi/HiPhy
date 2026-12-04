# Checkpoints

> **TODO — not yet released.** Trained checkpoints are not included yet.

## Release checklist

- [ ] `sft/` — supervised fine-tuned policy (`hiphy/training/sft.py`).
- [ ] `grpo/` — GRPO-trained policy (`hiphy/training/train_grpo.py`).
- [ ] Point `--model_name_or_path` in `hiphy/training/train.sh` and the
      `hiphy/inference/*` scripts at the relevant checkpoint directory once added.

## Expected layout

```
checkpoints/
├── sft/     # supervised fine-tuned policy
└── grpo/    # GRPO-trained policy
```
