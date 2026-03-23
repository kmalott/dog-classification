import os
import argparse
import json
import requests
from urllib.parse import urlparse

def image_download(input_file: str, 
        output_folder: str
    ):
    TIMEOUT = 3  # seconds

    # Create folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Load JSON
    with open(input_file, "r") as f:
        data = json.load(f)

    # get input file name
    input_name = os.path.splitext(input_file)[0]

    # Loop through entries
    for i, item in enumerate(data):
        url = item.get("original")
        
        if not url:
            continue

        try:
            # Get file extension safely
            # parsed = urlparse(url)
            # filename = os.path.basename(parsed.path)
            
            # # Fallback filename if needed
            # if not filename:
            
            filename = f"{input_name}_{i}.jpg"
            save_path = os.path.join(output_folder, filename)

            # Download
            response = requests.get(url, timeout=TIMEOUT)
            response.raise_for_status()  # raises error for bad status

            # Save file
            with open(save_path, "wb") as f:
                f.write(response.content)

            print(f"Downloaded: {filename}")

        except Exception as e:
            print(f"Failed ({i}): {url} | Error: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str)
    parser.add_argument("--output_folder", type=str)

    # pass all arguments to image_search
    image_download(**vars(parser.parse_args()))