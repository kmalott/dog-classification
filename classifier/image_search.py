import os
import argparse
import json
import dotenv
import serpapi

def image_search(search_query: str,
    output_file: str                 
):
    # reads variables from .env into os.environ
    dotenv.load_dotenv()  

    api_key = os.getenv("SERPAPI_KEY")
    if not api_key:
        raise RuntimeError("Missing SERPAPI_KEY. Set it in your environment or .env file.")

    client = serpapi.Client(api_key=api_key)
    results = client.search({
    "engine": "google_images",
    "q": search_query,
    "location": "Austin, Texas, United States",
    "google_domain": "google.com",
    "hl": "en",
    "gl": "us"
    })
    images_results = results["images_results"]

    with open("data.json", "w") as f:
        json.dump(images_results, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search_query", type=str)
    parser.add_argument("--output_file", type=str)

    # pass all arguments to image_search
    image_search(**vars(parser.parse_args()))