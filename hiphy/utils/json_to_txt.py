# import json 
# json_path = "/path/to/home/video_reasoning/datasets/prompt_index_to_prompt.json"
# with open(json_path, "r") as f:
#     data = json.load(f)
# def extract_one_per_group(data, version_index=0, limit=300, path=None):
#     """
#     version_index: 0 for line 1 (e.g. 001-1), 1 for line 2, 2 for line 3
#     """
#     all_values = list(data.values())
    
#     # Use slicing with a step of 3
#     # [start_index : end_index : step]
#     selected_values = all_values[version_index::3]
    
#     # Limit to the first 300 items found
#     subset = selected_values[:limit]
    
#     with open(path, "w", encoding="utf-8") as f:
        
#         for line in subset:
#             f.write(f"{line}\n")
            
#     print(f"Saved {len(subset)} lines to filtered_lines.txt")

# # Execute the script
# extract_one_per_group(data=data, path="phyworld.txt")

import json
import os

json_path = "/path/to/home/video_reasoning/datasets/prompt_index_to_prompt.json"
output_json_path = "/path/to/home/video_reasoning/datasets/phyworld_prompts_list.json"

def extract_prompts_as_list(input_path, output_path, version_index=0, limit=300):
    """
    Extracts only the prompt text into a simple JSON list.
    version_index: 0 for -1, 1 for -2, 2 for -3
    """
    with open(input_path, "r", encoding="utf-8") as f:
        # Load the dictionary
        data = json.load(f)

    # Sort keys to ensure we maintain the 001, 002, 003 order
    sorted_keys = sorted(data.keys())
    
    # Pick every 3rd key starting from your version_index
    target_keys = sorted_keys[version_index::3][:limit]
    
    # Extract just the values (the prompts) into a list
    prompt_list = [data[k] for k in target_keys]
    
    # Save as a JSON list
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(prompt_list, f, indent=4, ensure_ascii=False)
            
    print(f"Successfully saved {len(prompt_list)} prompts as a list to {output_path}")

# Run to get the first 300 prompts of the chosen version
extract_prompts_as_list(json_path, output_json_path, version_index=0)