import json
import os
import sys
import torch
from transformers import pipeline

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from hiphy.data_curation.system_prompt import system_prompt
# input_file = "datasets/splits/grpo_train.jsonl"
# output_file = "datasets/grpo_train_rules_2.jsonl"

# # This prompt instructs the LLM to extract the verifiable physical invariant
# SYSTEM_PROMPT = """Role
# You are a Physics Validator. Your goal is to extract one specific, verifiable physical rule or constraint from a detailed video description.
# Task
# Given an "Extended Caption," generate a one-sentence "Physical Rule" that a reward model can use to check the video's accuracy.
# Guidelines for the Rule
# 1. Focus on Conservation: Mention gravity, momentum, or material integrity (e.g., "The object must fall downward" or "The glass must shatter upon impact").
# 2. Describe Interaction: Focus on what happens when two objects meet.
# 3. Be Precise: Use the specific objects mentioned in the caption.
# 4. Format: Output ONLY the rule string. No "Rule:" prefix.
# Example
# Input: "A clear glass sphere falls vertically under gravity toward a hard marble surface, fracturing into shards upon contact."
# Output: The glass sphere shatters into fragments upon making contact with the marble surface."""

# model_path = "Qwen/Qwen2-7B-Instruct"


# print("Loading model...")
# pipe = pipeline(
#     "text-generation",
#     model=model_path,
#     torch_dtype=torch.bfloat16,
#     device_map="cuda"
# )
# print("Model loaded.")

def add_rule_column(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f_in, \
         open(output_path, "w", encoding="utf-8") as f_out:
        i=1
        for line in f_in:
            data = json.loads(line)
            
            # Extract the assistant's grounded prompt
            extended_caption = data["completion"][0]["content"]
            
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": extended_caption}
            ]

            # Standard inference (no batching)
            # do_sample=False and min_new_tokens=1 prevents empty generic_prompts
            outputs = pipe(
                messages,
                max_new_tokens=256,
                min_new_tokens=1, 
                do_sample=False,
                pad_token_id=pipe.tokenizer.eos_token_id
            )

            res = outputs[0]["generated_text"][-1]["content"].strip().lower()
            
            # Add the new key
            data["rule"] = res
            
            f_out.write(json.dumps(data) + "\n")
            if i % 10 == 0:
                f_out.flush()
                print(f"Processed {i}")
            i +=1


import json
# Define the paths
input_file = "/path/to/home/video_reasoning/scripts/stage_training/combined_multi.json"
output_file = "/path/to/home/video_reasoning/scripts/stage_training/stages_train_grpo_multi.jsonl"

# The specific system prompt for your expansion task

print(f"Converting dataset to SFT format...")

with open(input_file, "r", encoding="utf-8") as f_in:
    input_data = json.load(f_in)

count = 0
with open(output_file, "w", encoding="utf-8") as f_out:
    for data in input_data:
        # Skip entries where generic_prompt might be empty
        if not data.get("prompt"):
            continue
 
        sft_entry = {
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": data["prompt"]}
            ],
            "completion": [
                {"role": "assistant", "content": data["processes"]}
            ]
        }
 
        f_out.write(json.dumps(sft_entry) + "\n")
        count += 1
 
print(f"Success! Wrote {count} entries to {output_file}")