import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Extra Credit: Temporal Airbnb Seasonality and Modeling\n",
    "**Course**: EAS 510 Basics of AI  \n",
    "**Date**: December 2025\n",
    "\n",
    "## 1. Introduction\n",
    "This notebook explores temporal dynamics using InsideAirbnb calendar data. We will create a night-level panel dataset, perform seasonality analysis, and train XGBoost and Neural Network models."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import glob\n",
    "import os\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "pd.set_option('display.max_columns', None)\n",
    "%matplotlib inline"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Part 1: Build the Night-Level Panel Dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def process_city_date(city, date_folder, base_dir='../data/raw'):\n",
    "    \"\"\"\n",
    "    Loads listings and calendar data for a specific city and date, merges them,\n",
    "    and performs initial cleaning and feature engineering.\n",
    "    \"\"\"\n",
    "    listings_path = os.path.join(base_dir, city, date_folder, 'listings.csv.gz')\n",
    "    calendar_path = os.path.join(base_dir, city, date_folder, 'calendar.csv.gz')\n",
    "    \n",
    "    print(f\"Processing {city} - {date_folder}...\")\n",
    "    \n",
    "    # 1. Load Data\n",
    "    # Load only necessary columns from listings to save memory if needed, but for now we load all\n",
    "    # to ensure we have features for modeling later.\n",
    "    listings = pd.read_csv(listings_path)\n",
    "    calendar = pd.read_csv(calendar_path)\n",
    "    \n",
    "    print(f\"  Listings shape: {listings.shape}\")\n",
    "    print(f\"  Calendar shape: {calendar.shape}\")\n",
    "    \n",
    "    # 2. Merge\n",
    "    # Calendar is the base (night-level). Left join listings attributes to it.\n",
    "    df = pd.merge(calendar, listings, left_on='listing_id', right_on='id', how='left')\n",
    "    \n",
    "    # 3. Clean and Transform\n",
    "    # Price: remove '$', ',', convert to float\n",
    "    # Note: calendar has 'price', listings has 'price'. Usually we want the calendar price (nightly).\n",
    "    # The merge might have created suffixes. Calendar 'price' is usually just 'price'.\n",
    "    if 'price_x' in df.columns:\n",
    "        df.rename(columns={'price_x': 'price'}, inplace=True)\n",
    "    \n",
    "    df['price'] = df['price'].astype(str).str.replace('$', '').str.replace(',', '')\n",
    "    df['price'] = pd.to_numeric(df['price'], errors='coerce')\n",
    "    \n",
    "    # Available: t/f to 0/1 (is_booked: f=1, t=0)\n",
    "    df['is_booked'] = df['available'].map({'f': 1, 't': 0})\n",
    "    \n",
    "    # Date parsing\n",
    "    df['date'] = pd.to_datetime(df['date'])\n",
    "    \n",
    "    # 4. Time-based Features\n",
    "    df['month'] = df['date'].dt.month\n",
    "    df['day_of_week'] = df['date'].dt.dayofweek # 0=Monday, 6=Sunday\n",
    "    df['week_of_year'] = df['date'].dt.isocalendar().week\n",
    "    df['day_of_year'] = df['date'].dt.dayofyear\n",
    "    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)\n",
    "    \n",
    "    return df"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Define the dataset map based on what we downloaded\n",
    "DATA_MAP = {\n",
    "    \"Austin\": [\"2025-03-06\", \"2024-12-14\"],\n",
    "    \"Chicago\": [\"2025-03-11\", \"2024-12-18\"],\n",
    "    \"Santa_Cruz\": [\"2025-03-28\", \"2024-12-31\"],\n",
    "    \"Washington_DC\": [\"2025-03-13\", \"2024-12-18\"]\n",
    "}\n",
    "\n",
    "combined_sample = []\n",
    "\n",
    "for city, dates in DATA_MAP.items():\n",
    "    for date_folder in dates:\n",
    "        df_part = process_city_date(city, date_folder)\n",
    "        \n",
    "        # Store city/snapshot info if useful for analysis later\n",
    "        df_part['city'] = city\n",
    "        df_part['snapshot_date'] = date_folder\n",
    "        \n",
    "        # For efficiency in this assignment, we might want to drop rows with missing price if that's critical,\n",
    "        # but let's keep them for now. \n",
    "        \n",
    "        # Collect a sample for quick debugging/verification\n",
    "        combined_sample.append(df_part.head(1000))\n",
    "        \n",
    "        # In a real heavy workflow, we would save each processed chunk to parquet here.\n",
    "        # For this assignment, we might keep it in memory if RAM allows, or save to disk.\n",
    "        # Let's save a parquet file per city-date pair to intermediate folder\n",
    "        output_dir = f'../data/processed/{city}/{date_folder}'\n",
    "        os.makedirs(output_dir, exist_ok=True)\n",
    "        df_part.to_parquet(os.path.join(output_dir, 'panel.parquet'))\n",
    "        print(f\"  Saved to {output_dir}/panel.parquet\")\n",
    "\n",
    "sample_df = pd.concat(combined_sample, ignore_index=True)\n",
    "print(\"Processing complete. Sample shape:\", sample_df.shape)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "sample_df.head()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

os.makedirs("notebooks", exist_ok=True)
with open("notebooks/Extra_Credit_Assignment.ipynb", "w") as f:
    json.dump(notebook_content, f, indent=1)
