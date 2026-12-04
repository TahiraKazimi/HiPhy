import gdown
import os

def download_from_gdrive(url, output_path):
    """
    Downloads a ZIP file from a Google Drive public share link.
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # gdown handles the conversion from share link to download link
    print(f"Starting download to: {output_path}")
    gdown.download(url, output_path, quiet=False, fuzzy=True)
    
    if os.path.exists(output_path):
        print(f"✅ Success! File saved at {output_path}")
    else:
        print("❌ Download failed.")

if __name__ == "__main__":
    # Example share link format: 
    # https://drive.google.com/file/d/1A2B3C4D5E6F7G8H9I0J/view?usp=sharing
    GDRIVE_URL = "https://drive.google.com/file/d/1iVLl8I1h0biekyhGgv7G6RyAIwqmkP1T/view?usp=sharing"
    SAVE_AS = "/path/to/home/storyReward/eval/questions.zip"
    
    download_from_gdrive(GDRIVE_URL, SAVE_AS)