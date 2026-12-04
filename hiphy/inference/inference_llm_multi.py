import os
import sys
import torch
from transformers import pipeline
import json
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from hiphy.data_curation.system_prompt import system_prompt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str,
                        default="/path/to/data/video_physics/grpo-weights/videophy_grpo_2026-03-06-19-27/checkpoint-800")
    parser.add_argument("--input_file", type=str,
                        default="/path/to/home/video_reasoning/datasets/multi_one.json")
    parser.add_argument("--output_file", type=str,
                        default="/path/to/home/video_reasoning/datasets/multiphysics_1.jsonl")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--category", type=str, default=None,
                        help="Filter to a specific category")
    parser.add_argument("--ids", type=int, nargs="+", default=None,
                        help="Filter to specific prompt IDs")
    parser.add_argument("--resume", action="store_true",
                        help="Skip already processed prompt IDs in output file")
    args = parser.parse_args()

    # Load model
    print("Loading model...")
    pipe = pipeline(
        "text-generation",
        model=args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda"
    )
    pipe.tokenizer.padding_side = "left"
    if pipe.tokenizer.pad_token_id is None:
        pipe.tokenizer.pad_token_id = pipe.tokenizer.eos_token_id
    print("Model loaded.")

    # Load prompts
    with open(args.input_file, "r") as f:
        data = json.load(f)

    prompts = data["prompts"]

    # Filter by category
    if args.category:
        prompts = [p for p in prompts if p["category"] == args.category]
        print(f"Filtered to category '{args.category}': {len(prompts)} prompts")

    # Filter by IDs
    if args.ids:
        prompts = [p for p in prompts if p["id"] in args.ids]
        print(f"Filtered to IDs {args.ids}: {len(prompts)} prompts")

    # Resume: skip already processed IDs
    done_ids = set()
    if args.resume and os.path.exists(args.output_file):
        with open(args.output_file, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    done_ids.add(entry["id"])
        prompts = [p for p in prompts if p["id"] not in done_ids]
        print(f"Resume: {len(done_ids)} already done, {len(prompts)} remaining")

    if not prompts:
        print("No prompts to process.")
        return

    # Build messages
    all_messages = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": entry["prompt"]}
        ]
        for entry in prompts
    ]

    print(f"Running batched inference on {len(prompts)} prompts with batch_size={args.batch_size}...")

    mode = "a" 
    
    with open(args.output_file, mode, encoding="utf-8") as f_out:
        for i in range(0, len(all_messages), args.batch_size):
            batch_messages = all_messages[i : i + args.batch_size]
            batch_entries = prompts[i : i + args.batch_size]

            outputs = pipe(
                batch_messages,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=1,
                do_sample=True,
                batch_size=args.batch_size,
                pad_token_id=pipe.tokenizer.eos_token_id
            )

            for entry, output in zip(batch_entries, outputs):
                res = output[0]["generated_text"][-1]["content"].strip().lower()

                result = {
                    "id": entry["id"],
                    "prompt": entry["prompt"],
                    "category": entry["category"],
                    "processes": entry.get("processes", []),
                    "difficulty": entry.get("difficulty", ""),
                    "response": res,
                }
                f_out.write(json.dumps(result) + "\n")

            f_out.flush()
            print(f"Processed {min(i + args.batch_size, len(prompts))}/{len(prompts)}")

    print(f"Inference complete. Saved to {args.output_file}")


if __name__ == "__main__":
    import os
    main()