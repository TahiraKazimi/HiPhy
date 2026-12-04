import os
import subprocess
import sys

def get_id_from_url(url):
    """Extract file or folder ID from a Google Drive URL."""
    if "folders/" in url:
        # https://drive.google.com/drive/folders/FOLDER_ID?...
        folder_id = url.split("folders/")[1].split("?")[0].split("/")[0]
        return folder_id, "folder"
    elif "file/d/" in url:
        # https://drive.google.com/file/d/FILE_ID/view?...
        file_id = url.split("file/d/")[1].split("/")[0]
        return file_id, "file"
    elif "id=" in url:
        # https://drive.google.com/uc?id=FILE_ID&...
        file_id = url.split("id=")[1].split("&")[0]
        return file_id, "file"
    else:
        # Assume raw ID was passed directly
        return url.strip(), "unknown"

def download_from_gdrive(gdrive_url, dest_dir="/path/to/data/grpo-weights"):
    # 1. Ensure destination directory exists
    if not os.path.exists(dest_dir):
        print(f"Creating directory: {dest_dir}")
        try:
            user = os.getenv("USER", os.getenv("LOGNAME", "root"))
            subprocess.run(["sudo", "mkdir", "-p", dest_dir], check=True)
            subprocess.run(["sudo", "chown", f"{user}:{user}", dest_dir], check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error creating directory: {e}")
            return False

    os.chdir(dest_dir)
    print(f"Downloading to: {dest_dir}")

    # 2. Parse URL
    item_id, item_type = get_id_from_url(gdrive_url)
    print(f"Detected: {item_type} | ID: {item_id}")

    # 3. Download
    try:
        if item_type == "folder":
            cmd = ["gdown", "--folder", item_id]
        elif item_type == "file":
            cmd = ["gdown", item_id]
        else:
            # Unknown — try as file first, retry as folder if it fails
            print("Could not detect type from URL, trying as file...")
            result = subprocess.run(["gdown", item_id])
            if result.returncode != 0:
                print("File download failed, retrying as folder...")
                result = subprocess.run(["gdown", "--folder", item_id])
                if result.returncode != 0:
                    print("Both file and folder download failed.")
                    return False
            print("Download complete!")
            return True

        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print("Download complete!")
        return True

    except subprocess.CalledProcessError:
        print(
            "\nDownload failed. Common causes:\n"
            "  - File/folder is not shared as 'Anyone with the link'\n"
            "  - File is too large (try: pip install gdown --upgrade)\n"
            "  - Rate limited by Google Drive\n"
        )
        return False
    except FileNotFoundError:
        print("'gdown' not found. Install it: pip install gdown")
        return False

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python g_download.py <google_drive_url_or_id> [dest_dir]")
        print("\nExamples:")
        print("  python g_download.py https://drive.google.com/file/d/ABC123/view")
        print("  python g_download.py https://drive.google.com/drive/folders/XYZ789")
        print("  python g_download.py ABC123 /my/custom/path")
        sys.exit(1)

    url = sys.argv[1]
    dest = sys.argv[2] if len(sys.argv) >= 3 else "/path/to/data/grpo-weights"
    download_from_gdrive(url, dest)