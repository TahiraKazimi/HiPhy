# import json
# import random
# import os
# import requests
# from tqdm import tqdm # Optional: for a progress bar

# def download_random_videos(json_file_path, output_dir, num_samples=100):
#     # 1. Create the directory if it doesn't exist
#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir)
#         print(f"Created directory: {output_dir}")

#     # 2. Load the JSON file
#     try:
#         with open(json_file_path, 'r') as f:
#             data = json.load(f)
#     except FileNotFoundError:
#         print("Error: JSON file not found.")
#         return

#     # 3. Extract the list of URLs
#     # Based on your provided structure: data['train']['video_url']
#     video_urls = data.get("train", {}).get("video_url", [])
    
#     if not video_urls:
#         print("Error: No video URLs found in the JSON file.")
#         return

#     # 4. Choose 100 random links (or total available if less than 100)
#     num_to_download = min(len(video_urls), num_samples)
#     selected_urls = random.sample(video_urls, num_to_download)
#     print(f"Selected {num_to_download} random videos for download.")

#     # 5. Download the videos
#     for url in tqdm(selected_urls, desc="Downloading videos"):
#         # Get the filename from the URL
#         filename = url.split('/')[-1]
#         file_path = os.path.join(output_dir, filename)

#         try:
#             # Use stream=True to handle large video files efficiently
#             with requests.get(url, stream=True) as r:
#                 r.raise_for_status()
#                 with open(file_path, 'wb') as f:
#                     for chunk in r.iter_content(chunk_size=8192):
#                         f.write(chunk)
#         except Exception as e:
#             print(f"\nFailed to download {url}: {e}")

#     print(f"\nTask complete. Videos are saved in: {os.path.abspath(output_dir)}")

# if __name__ == "__main__":
#     # CONFIGURATION
#     JSON_PATH = '/path/to/home/video_reasoning/datasets/videophy_full.json'      # Path to your json file
#     SAVE_DIRECTORY = '/path/to/home/video_reasoning/wan_wisa_captions/downloaded_videos' 
#     os.makedirs(SAVE_DIRECTORY, exist_ok=True)
#     download_random_videos(JSON_PATH, SAVE_DIRECTORY, num_samples=100)

import os
import requests
from tqdm import tqdm

def download_wisa_zip():
    # 1. Path Configuration
    # The 'resolve' link bypasses the Xet client requirement
    url = "https://huggingface.co/datasets/qihoo360/WISA-80K/resolve/dddbd5683581c2ebf0b463e2b1c3342b2094bfb3/data/videos/0.zip"
    
    target_dir = "/path/to/data"
    file_path = os.path.join(target_dir, "0.zip")

    # 2. Create the directory if needed
    os.makedirs(target_dir, exist_ok=True)

    # 3. Stream the 3.63 GB download
    print(f"Starting download to: {file_path}")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        # Get total size for the progress bar
        total_size = int(response.headers.get('content-length', 0))
        
        with open(file_path, 'wb') as f, tqdm(
            desc="101.zip",
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024): # 1MB chunks
                size = f.write(chunk)
                bar.update(size)
        
        print("\n✅ Download complete!")
        
    except Exception as e:
        print(f"\n❌ Error during download: {e}")

if __name__ == "__main__":
    download_wisa_zip()