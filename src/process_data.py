import pandas as pd
import numpy as np
import os

def process_city_date(city, date_folder, base_dir='data/raw'):
    listings_path = os.path.join(base_dir, city, date_folder, 'listings.csv.gz')
    calendar_path = os.path.join(base_dir, city, date_folder, 'calendar.csv.gz')
    
    print(f"Processing {city} - {date_folder}...")
    try:
        listings = pd.read_csv(listings_path)
        calendar = pd.read_csv(calendar_path)
    except Exception as e:
        print(f"Error loading {city}/{date_folder}: {e}")
        return None
    
    # Merge
    # Rename id to listing_id in listings if needed, or use left_on/right_on
    # Calendar has listing_id, listings has id
    df = pd.merge(calendar, listings, left_on='listing_id', right_on='id', how='left')
    
    # Clean Price
    # Prefer calendar price if available
    price_col = 'price_x' if 'price_x' in df.columns else 'price'
    
    df['cleaned_price'] = df[price_col].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)
    df['cleaned_price'] = pd.to_numeric(df['cleaned_price'], errors='coerce')
    
    # Clean Available
    df['is_booked'] = df['available'].map({'f': 1, 't': 0})
    
    # Date parsing
    df['date'] = pd.to_datetime(df['date'])
    
    # Time features
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    df['week_of_year'] = df['date'].dt.isocalendar().week
    df['day_of_year'] = df['date'].dt.dayofyear
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    return df

DATA_MAP = {
    "Austin": ["2025-03-06", "2024-12-14"],
    "Chicago": ["2025-03-11", "2024-12-18"],
    "Santa_Cruz": ["2025-03-28", "2024-12-31"],
    "Washington_DC": ["2025-03-13", "2024-12-18"]
}

for city, dates in DATA_MAP.items():
    for date_folder in dates:
        df = process_city_date(city, date_folder)
        if df is not None:
            output_dir = f'data/processed/{city}/{date_folder}'
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, 'panel.parquet')
            df.to_parquet(output_path)
            print(f"Saved {output_path}")

print("All processing done.")
