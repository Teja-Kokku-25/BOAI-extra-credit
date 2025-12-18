# Airbnb Seasonality and Modeling - Extra Credit Assignment

## Overview
This project analyzes temporal dynamics, seasonality, and pricing models for Airbnb listings in Austin, Chicago, Santa Cruz, and Washington DC.

## Deliverables
- **Notebook**: `notebooks/Extra_Credit_Assignment.ipynb` (Contains all code and analysis)
- **Data**: 
    - Raw data in `data/raw/`
    - Processed data in `data/processed/`
- **Images**: Seasonality plots in `images/`
- **Logs**: TensorBoard logs in `logs/`

## Instructions
1. **Environment Setup**:
   ```bash
   pip install -r requirements.txt
   ```
   Note: Requires `pyarrow` for parquet operations.

2. **Data Download**:
   Data has been downloaded to `data/raw`. If needed, run:
   ```bash
   python download_data.py
   ```

3. **Running the Analysis**:
   Open `notebooks/Extra_Credit_Assignment.ipynb` and run all cells.
   Alternatively, run the source scripts:
   - `python src/process_data.py`: Builds the panel dataset.
   - `python src/seasonality_analysis.py`: Generates seasonality plots.
   - `python src/modeling.py`: Runs XGBoost and Neural Network training.

4. **TensorBoard**:
   To view training logs:
   ```bash
   tensorboard --logdir logs
   ```
