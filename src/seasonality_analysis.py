import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set(style="whitegrid")

def analyze_seasonality(city, date_folder, base_dir='data/processed', output_dir='images'):
    parquet_path = os.path.join(base_dir, city, date_folder, 'panel.parquet')
    print(f"Analyzing {city} - {date_folder}...")
    
    if not os.path.exists(parquet_path):
        print(f"Skipping {parquet_path}, not found.")
        return
        
    import gc
    
    # Only load necessary columns to avoid OOM (Parquet file contains duplicate text cols)
    cols = ['month', 'cleaned_price', 'is_booked', 'is_weekend', 'room_type']
    # Check if cols exist (paranoid check not needed if we trust process_data, but good practice)
    # read_parquet supports 'columns' arg.
    
    try:
        df = pd.read_parquet(parquet_path, columns=cols)
    except Exception as e:
        print(f"Error loading {parquet_path}: {e}. Retrying with all columns (risky)...")
        df = pd.read_parquet(parquet_path) # Fallback

    # Ensure output dir exists
    city_output_dir = os.path.join(output_dir, city, date_folder)
    os.makedirs(city_output_dir, exist_ok=True)
    
    # 1. Aggregations
    # Mean Price by Month
    monthly_price = df.groupby('month')['cleaned_price'].mean()
    monthly_booking = df.groupby('month')['is_booked'].mean()
    
    # Weekend vs Weekday
    weekend_price = df.groupby('is_weekend')['cleaned_price'].mean()
    weekend_booking = df.groupby('is_weekend')['is_booked'].mean()
    
    # 2. Plots
    
    # Plot 1: Average Price by Month
    plt.figure(figsize=(10, 6))
    monthly_price.plot(kind='line', marker='o')
    plt.title(f'{city} ({date_folder}): Average Price by Month')
    plt.xlabel('Month')
    plt.ylabel('Average Price ($)')
    plt.savefig(os.path.join(city_output_dir, 'price_by_month.png'))
    plt.close()
    
    # Plot 2: Average Booking Probability by Month
    plt.figure(figsize=(10, 6))
    monthly_booking.plot(kind='line', marker='o', color='orange')
    plt.title(f'{city} ({date_folder}): Average Booking Probability by Month')
    plt.xlabel('Month')
    plt.ylabel('Booking Probability')
    plt.savefig(os.path.join(city_output_dir, 'booking_by_month.png'))
    plt.close()
    
    # Plot 3: Weekend vs Weekday (Bar Chart)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Price
    weekend_price.plot(kind='bar', ax=axes[0], color=['skyblue', 'salmon'])
    axes[0].set_xticklabels(['Weekday', 'Weekend'], rotation=0)
    axes[0].set_title('Average Price: Weekday vs Weekend')
    axes[0].set_ylabel('Price ($)')
    
    # Booking
    weekend_booking.plot(kind='bar', ax=axes[1], color=['skyblue', 'salmon'])
    axes[1].set_xticklabels(['Weekday', 'Weekend'], rotation=0)
    axes[1].set_title('Booking Prob: Weekday vs Weekend')
    axes[1].set_ylabel('Probability')
    
    plt.suptitle(f'{city} ({date_folder}): Weekend Effects')
    plt.tight_layout()
    plt.savefig(os.path.join(city_output_dir, 'weekend_effect.png'))
    plt.close()

    # Plot 4: Grouped by Room Type (if exists)
    if 'room_type' in df.columns:
        plt.figure(figsize=(12, 7))
        # Group by month and room_type
        room_type_price = df.groupby(['month', 'room_type'])['cleaned_price'].mean().unstack()
        room_type_price.plot(marker='o')
        plt.title(f'{city} ({date_folder}): Price by Month & Room Type')
        plt.xlabel('Month')
        plt.ylabel('Price ($)')
        plt.legend(title='Room Type')
        plt.savefig(os.path.join(city_output_dir, 'price_by_room_type.png'))
        plt.close()

DATA_MAP = {
    "Austin": ["2025-03-06", "2024-12-14"],
    "Chicago": ["2025-03-11", "2024-12-18"],
    "Santa_Cruz": ["2025-03-28", "2024-12-31"],
    "Washington_DC": ["2025-03-13", "2024-12-18"]
}

for city, dates in DATA_MAP.items():
    for date_folder in dates:
        analyze_seasonality(city, date_folder)
        import gc
        gc.collect()

print("Seasonality analysis complete.")
