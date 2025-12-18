import os
import requests
import time

DATA_MAP = {
    "Austin": [
        ("2025-03-06", "https://data.insideairbnb.com/united-states/tx/austin/2025-03-06/data/listings.csv.gz"),
        ("2025-03-06", "https://data.insideairbnb.com/united-states/tx/austin/2025-03-06/data/calendar.csv.gz"),
        ("2024-12-14", "https://data.insideairbnb.com/united-states/tx/austin/2024-12-14/data/listings.csv.gz"),
        ("2024-12-14", "https://data.insideairbnb.com/united-states/tx/austin/2024-12-14/data/calendar.csv.gz"),
    ],
    "Chicago": [
        ("2025-03-11", "https://data.insideairbnb.com/united-states/il/chicago/2025-03-11/data/listings.csv.gz"),
        ("2025-03-11", "https://data.insideairbnb.com/united-states/il/chicago/2025-03-11/data/calendar.csv.gz"),
        ("2024-12-18", "https://data.insideairbnb.com/united-states/il/chicago/2024-12-18/data/listings.csv.gz"),
        ("2024-12-18", "https://data.insideairbnb.com/united-states/il/chicago/2024-12-18/data/calendar.csv.gz"),
    ],
    "Santa_Cruz": [
        ("2025-03-28", "https://data.insideairbnb.com/united-states/ca/santa-cruz-county/2025-03-28/data/listings.csv.gz"),
        ("2025-03-28", "https://data.insideairbnb.com/united-states/ca/santa-cruz-county/2025-03-28/data/calendar.csv.gz"),
        ("2024-12-31", "https://data.insideairbnb.com/united-states/ca/santa-cruz-county/2024-12-31/data/listings.csv.gz"),
        ("2024-12-31", "https://data.insideairbnb.com/united-states/ca/santa-cruz-county/2024-12-31/data/calendar.csv.gz"),
    ],
    "Washington_DC": [
        ("2025-03-13", "https://data.insideairbnb.com/united-states/dc/washington-dc/2025-03-13/data/listings.csv.gz"),
        ("2025-03-13", "https://data.insideairbnb.com/united-states/dc/washington-dc/2025-03-13/data/calendar.csv.gz"),
        ("2024-12-18", "https://data.insideairbnb.com/united-states/dc/washington-dc/2024-12-18/data/listings.csv.gz"),
        ("2024-12-18", "https://data.insideairbnb.com/united-states/dc/washington-dc/2024-12-18/data/calendar.csv.gz"),
    ],
}

BASE_DIR = "data/raw"

def download_file(url, filepath):
    if os.path.exists(filepath):
        print(f"Skipping {filepath}, already exists.")
        return

    print(f"Downloading {url} to {filepath}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Done.")
        time.sleep(1) # Be nice to the server
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)

def main():
    for city, downloads in DATA_MAP.items():
        for date, url in downloads:
            filename = url.split('/')[-1]
            # Directory structure: data/raw/City/Date/filename
            dir_path = os.path.join(BASE_DIR, city, date)
            os.makedirs(dir_path, exist_ok=True)
            
            filepath = os.path.join(dir_path, filename)
            download_file(url, filepath)

if __name__ == "__main__":
    main()
