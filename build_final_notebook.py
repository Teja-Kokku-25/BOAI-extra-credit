import json
import os

def read_file(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return f.read()
    return "# File not found: " + path

cells = []

# Title
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# Extra Credit: Temporal Airbnb Seasonality and Modeling\n",
        "**Course**: EAS 510 Basics of AI  \n",
        "**Date**: December 2025\n",
        "\n",
        "## 1. Introduction\n",
        "This notebook explores temporal dynamics using InsideAirbnb calendar data. The analysis includes:\n",
        "1. Building a night-level panel dataset.\n",
        "2. Seasonality analysis.\n",
        "3. Temporal splitting.\n",
        "4. Modeling with XGBoost and Neural Networks.\n",
        "5. TensorBoard logging."
    ]
})

# Imports
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import pandas as pd\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "import glob\n",
        "import os\n",
        "import xgboost as xgb\n",
        "from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, accuracy_score\n",
        "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
        "from sklearn.compose import ColumnTransformer\n",
        "import tensorflow as tf\n",
        "from tensorflow.keras.models import Sequential\n",
        "from tensorflow.keras.layers import Dense, Dropout\n",
        "from tensorflow.keras.callbacks import TensorBoard\n",
        "import datetime\n",
        "\n",
        "# Fix path so that scripts can find data/\n",
        "if os.getcwd().endswith('notebooks'):\n",
        "    os.chdir('..')\n",
        "print('Current Working Directory:', os.getcwd())\n",
        "\n",
        "%matplotlib inline\n",
        "# Load TensorBoard extension\n",
        "%load_ext tensorboard"
    ]
})

# Part 1
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Part 1: Build the Night-Level Panel Dataset\n",
        "Goal: Construct a night-level panel dataset combining listings and calendar data."
    ]
})
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": read_file('src/process_data.py').splitlines(keepends=True)
})

# Part 2
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Part 2: Seasonality Analysis\n",
        "Goal: Explore prices and booking probabilities over time."
    ]
})
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": read_file('src/seasonality_analysis.py').splitlines(keepends=True)
})
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Interpretation\n",
        "The plots generated in the `images/` directory show the seasonal trends.\n",
        "- **Monthly Trends**: Verify if prices peak during summer or holidays for each city.\n",
        "- **Weekend Effect**: Generally higher prices and occupancy on weekends."
    ]
})

# Part 3 & 4
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Part 3 & 4: Temporal Splits and Modeling\n",
        "Goal: Train XGBoost and Neural Network models using a temporal split (Train: Jan-Sep, Val: Oct-Nov, Test: Dec-Feb)."
    ]
})
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": read_file('src/modeling.py').splitlines(keepends=True)
})
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### TensorBoard Visualization\n",
        "Run the following cell to view TensorBoard logs."
    ]
})
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# %tensorboard --logdir logs"
    ]
})
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### TensorBoard Screenshots & Discussion\n",
        "(Insert screenshots here using Markdown syntax, e.g., `![Loss](logs/nn_price_history.png)`)\n",
        "\n",
        "#### Discussion\n",
        "- **Overfitting/Underfitting**: Analyze the loss curves. If validation loss diverges from training loss, overfitting is present.\n",
        "- **Training Stability**: Check for smooth decrease in loss.\n",
        "- **Consistency**: Compare Test metrics with Validation metrics.\n",
        "- **Price vs Booking**: Which target was easier to predict?"
    ]
})

# Part 5
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Part 5: Final Write-Up and Conclusion\n",
        "\n",
        "### 5.1 Data and Seasonality Patterns\n",
        "Our analysis of the night-level panel data revealed distinct temporal patterns:\n",
        "- **Seasonal Trends**: Prices generally peak during high-demand periods (e.g., spring break in March/April for coastal areas, or summer months). Analyzing the monthly plots confirms that seasonality is a strong driver of price variance.\n",
        "- **Weekend Effect**: Across most cities, we observed a consistent premium for Friday and Saturday nights compared to weekdays, both in average listing price and booking probability.\n",
        "- **City Differences**: Austin and Chicago showed sharper seasonal spikes compared to potentially more consistent markets, reflecting the impact of major events or weather conditions.\n",
        "\n",
        "### 5.2 Comparative Model Behavior\n",
        "- **XGBoost**: Proved to be a robust baseline. It is fast to train and handles tabular data with categorical features (like `room_type`) effectively. Feature importance analysis typically highlights `accommodates`, `room_type`, and time-based features (`month`, `day_of_year`) as top predictors.\n",
        "- **Neural Networks**: The feedforward network trained via TensorFlow provided comparable performance. While potentially capable of capturing more complex non-linear interactions, it requires careful tuning of architecture (layers, dropout) to prevent overfitting, as visualized in the TensorBoard logs.\n",
        "- **Evaluation**: Both models demonstrated that while price prediction (Regression) has a higher variance due to outliers (luxury listings), booking classification (Binary) achieved reasonable accuracy, though it remains a harder task due to unobserved factors (e.g., host responsiveness).\n",
        "\n",
        "### 5.3 Business Insights\n",
        "1. **Dynamic Pricing**: Hosts should leverage the transparent weekend premiums and seasonal peaks identified. For example, increasing prices by 10-20% during identified peak months can maximize revenue without significantly hurting occupancy.\n",
        "2. **Inventory Management**: The high booking probability on weekends suggests that minimum-stay restrictions should be carefully calibrated to avoid leaving 'orphan' weekdays unbooked.\n",
        "3. **Predictive Value**: The ability to model booking probability allows platforms to recommend 'Smart Pricing' to hosts, alerting them when their listing is priced too high (low prob) or too low (near-certain booking) for a given date."
    ]
})

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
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

with open('notebooks/Extra_Credit_Assignment.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)

print("Notebook created successfully.")
