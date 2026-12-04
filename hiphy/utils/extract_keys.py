import json

# 1. Load your original JSON file
# Replace 'input_data.json' with your actual filename
with open('datasets/wisa-80k.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 2. Extract only the 'captions' field from each item
# We use a list comprehension for a clean, one-liner approach
prompt_dataset = [item['captions'] for item in data if 'captions' in item]

# 3. Save the result to a new JSON file
with open('datasets/prompts_wisa_80k.json', 'w', encoding='utf-8') as f:
    json.dump(prompt_dataset, f, indent=4)

print(f"Successfully extracted {len(prompt_dataset)} prompts!")