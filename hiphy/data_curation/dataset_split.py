import json
import random
import os

input_file = "datasets/sft_expansion_dataset.jsonl"
output_dir = "datasets/splits"
os.makedirs(output_dir, exist_ok=True)

# Define split ratios
SFT_RATIO = 0.50
GRPO_RATIO = 0.40
# Remaining 10% will be TEST

print("Loading dataset...")
with open(input_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

# Shuffle to ensure diverse physical phenomena are distributed across splits
random.seed(42) # For reproducibility
random.shuffle(lines)

total_count = len(lines)
sft_end = int(total_count * SFT_RATIO)
grpo_end = sft_end + int(total_count * GRPO_RATIO)

splits = {
    "sft_train.jsonl": lines[:sft_end],
    "grpo_train.jsonl": lines[sft_end:grpo_end],
    "test.jsonl": lines[grpo_end:]
}



for filename, data in splits.items():
    output_path = os.path.join(output_dir, filename)
    with open(output_path, "w", encoding="utf-8") as f:
        for line in data:
            f.write(line)
    print(f"Saved {len(data)} samples to {output_path}")

print("Splitting complete.")