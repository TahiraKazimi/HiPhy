import os
import sys
import torch
from transformers import pipeline
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from hiphy.data_curation.system_prompt import system_prompt

model_path = "<path/to/grpo-checkpoint>"
input_file = "<path/to/input_prompts.json>"
output_file = "<path/to/output.jsonl>"

print("Loading model...")
pipe = pipeline(
    "text-generation",
    model=model_path,
    torch_dtype=torch.bfloat16,
    device_map="cuda"
)
pipe.tokenizer.padding_side = "left"
if pipe.tokenizer.pad_token_id is None:
    pipe.tokenizer.pad_token_id = pipe.tokenizer.eos_token_id
print("Model loaded.")



with open(input_file) as f:
    raw = json.load(f)

# Handle both formats: plain list or object with "prompts" key
if isinstance(raw, list):
    data = raw
elif isinstance(raw, dict) and "prompts" in raw:
    data = [entry["prompt"] for entry in raw["prompts"]]
else:
    raise ValueError("Unexpected JSON format")


# all_messages = [
#     [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": p["prompt"]}
#     ]
#     for p in data
# ]

all_messages = [
    [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": p}
    ]
    for p in data
]

BATCH_SIZE = 16  # tune based on your GPU memory
# print(f"Running batched inference on {len(data)} prompts with batch_size={BATCH_SIZE}...")
# with open(output_file, "w", encoding="utf-8") as f_out:
#     for i in range(0, len(all_messages), BATCH_SIZE):
#         if i > 300:
#             break
#         batch = all_messages[i : i + BATCH_SIZE]
#         batch_prompts = data[i : i + BATCH_SIZE]

#         outputs = pipe(
#             batch,
#             max_new_tokens=512,
#             min_new_tokens=1,
#             do_sample=True,
#             temperature=0.9,
#             batch_size=BATCH_SIZE,
#             pad_token_id=pipe.tokenizer.eos_token_id
#         )

#         for j, prompt in enumerate(batch_prompts):
#             res = outputs[j][0]["generated_text"][-1]["content"].strip().lower()
#             f_out.write(json.dumps({prompt: res}) + "\n")

#         f_out.flush()
#         print(f"Processed {min(i + BATCH_SIZE, len(data))}/{len(data)}")
# print(f"Inference complete. Saved to {output_file}")



print(f"Running batched inference on {len(data)} prompts with batch_size={BATCH_SIZE}...")
with open(output_file, "w", encoding="utf-8") as f_out:
    for i in range(0, len(all_messages), BATCH_SIZE):
        # if i > 300:
        #     break
        batch = all_messages[i : i + BATCH_SIZE]
        batch_prompts = data[i : i + BATCH_SIZE]

        # Duplicate each message for 2 runs
        doubled_batch = [msg for msg in batch for _ in range(1)]
        import time
        start_time = time.time()
        outputs = pipe(
            doubled_batch,
            max_new_tokens=512,
            min_new_tokens=1,
            do_sample=True,
            temperature=0.9,
            batch_size=BATCH_SIZE,
            pad_token_id=pipe.tokenizer.eos_token_id
        )
        end_time = time.time()
        print(f"Time taken: {end_time - start_time} seconds")
        # for j, prompt in enumerate(batch_prompts):
        #     res1 = outputs[j * 4][0]["generated_text"][-1]["content"].strip().lower()
        #     res2 = outputs[j * 4 + 1][0]["generated_text"][-1]["content"].strip().lower()
        #     res3 = outputs[j * 4 + 2][0]["generated_text"][-1]["content"].strip().lower()
        #     res4 = outputs[j * 4 + 3][0]["generated_text"][-1]["content"].strip().lower()
        #     f_out.write(json.dumps({"prompt": prompt, "run": 1, "response": res1}) + "\n")
        #     f_out.write(json.dumps({"prompt": prompt, "run": 2, "response": res2}) + "\n")
        #     f_out.write(json.dumps({"prompt": prompt, "run": 3, "response": res3}) + "\n")
        #     f_out.write(json.dumps({"prompt": prompt, "run": 4, "response": res4}) + "\n")

        for j, prompt in enumerate(batch_prompts):
            res1 = outputs[j * 4][0]["generated_text"][-1]["content"].strip().lower()
            # res2 = outputs[j * 4 + 1][0]["generated_text"][-1]["content"].strip().lower()
            # res3 = outputs[j * 4 + 2][0]["generated_text"][-1]["content"].strip().lower()
            # res4 = outputs[j * 4 + 3][0]["generated_text"][-1]["content"].strip().lower()
            # f_out.write(json.dumps({prompt: res1}) + "\n")
            # f_out.write(json.dumps({prompt: res2}) + "\n")
            # f_out.write(json.dumps({ prompt: res3}) + "\n")
            # f_out.write(json.dumps({ prompt: res4}) + "\n")

        f_out.flush()
        print(f"Processed {min(i + BATCH_SIZE, len(data))}/{len(data)}")
print(f"Inference complete. Saved to {output_file}")
