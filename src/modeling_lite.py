import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import TensorBoard
import datetime

# 1. Load Data
def load_data(processed_dir='data/processed', sample_frac=0.1):
    print("Loading data...")
    files = glob.glob(os.path.join(processed_dir, '*', '*', '*.parquet'))
    dfs = []
    for f in files:
        df = pd.read_parquet(f)
        # Extract City from path
        parts = f.split(os.sep)
        city = parts[-3]
        df['city'] = city
        # Sample immediately
        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=42)
        dfs.append(df)
    
    if not dfs:
        raise ValueError("No data found!")
        
    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Loaded dataframe shape: {full_df.shape}")
    return full_df

def prepare_data(df):
    print("Preparing data...")
    df['month'] = df['date'].dt.month
    df = df.sort_values('date')
    df = df.dropna(subset=['cleaned_price', 'is_booked'])
    
    numeric_features = ['accommodates', 'beds', 'month', 'day_of_week', 'week_of_year', 'day_of_year', 'is_weekend']
    categorical_features = ['room_type', 'city']
    
    for col in numeric_features:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        else:
             df[col] = 0
             
    feature_cols = numeric_features + categorical_features
    X = df[feature_cols].copy()
    y_price = df['cleaned_price']
    y_booked = df['is_booked']
    
    # Train: Jan-Sep 2025
    # Val: Oct-Nov 2025
    # Test: Dec 2025 - Feb 2026
    
    train_mask = (df['date'] >= '2025-01-01') & (df['date'] <= '2025-09-30')
    val_mask = (df['date'] >= '2025-10-01') & (df['date'] <= '2025-11-30')
    test_mask = (df['date'] >= '2025-12-01') & (df['date'] <= '2026-02-28')
    
    X_train = X[train_mask]
    y_price_train = y_price[train_mask]
    y_booked_train = y_booked[train_mask]
    
    X_val = X[val_mask]
    y_price_val = y_price[val_mask]
    y_booked_val = y_booked[val_mask]
    
    X_test = X[test_mask]
    y_price_test = y_price[test_mask]
    y_booked_test = y_booked[test_mask]
    
    print(f"Train/Val/Test shapes: {X_train.shape}, {X_val.shape}, {X_test.shape}")
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    print(" fitting preprocessor...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    
    try:
        cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
        feature_names = numeric_features + list(cat_feature_names)
    except:
        feature_names = numeric_features + [f"cat_{i}" for i in range(X_train_processed.shape[1]-len(numeric_features))]

    return (X_train_processed, y_price_train, y_booked_train, 
            X_val_processed, y_price_val, y_booked_val, 
            X_test_processed, y_price_test, y_booked_test, feature_names)

def run_xgboost(data):
    X_train, y_price_train, y_booked_train, X_val, y_price_val, y_booked_val, X_test, y_price_test, y_booked_test, feat_names = data
    
    print("\nTraining XGBoost Regressor (Price)...")
    xgb_reg = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=50, max_depth=5, learning_rate=0.1)
    xgb_reg.fit(X_train, y_price_train, eval_set=[(X_val, y_price_val)], verbose=0)
    
    preds = xgb_reg.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_price_test, preds))
    mae = mean_absolute_error(y_price_test, preds)
    print(f"XGB Price - RMSE: {rmse:.2f}, MAE: {mae:.2f}")
    
    print("\nTraining XGBoost Classifier (Booking)...")
    xgb_clf = xgb.XGBClassifier(objective='binary:logistic', n_estimators=50, max_depth=5, learning_rate=0.1)
    xgb_clf.fit(X_train, y_booked_train, eval_set=[(X_val, y_booked_val)], verbose=0)
    
    preds_prob = xgb_clf.predict_proba(X_test)[:, 1]
    preds_class = xgb_clf.predict(X_test)
    auc = roc_auc_score(y_booked_test, preds_prob)
    acc = accuracy_score(y_booked_test, preds_class)
    print(f"XGB Booking - AUC: {auc:.4f}, Accuracy: {acc:.4f}")
    
    return xgb_reg, xgb_clf

def run_nn(data):
    X_train, y_price_train, y_booked_train, X_val, y_price_val, y_booked_val, X_test, y_price_test, y_booked_test, _ = data
    
    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()
        X_val = X_val.toarray()
        X_test = X_test.toarray()
    
    input_dim = X_train.shape[1]
    
    print("\nTraining NN Regressor (Price)...")
    model_reg = Sequential([
        Dense(64, activation='relu', input_dim=input_dim),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model_reg.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    history_reg = model_reg.fit(X_train, y_price_train, validation_data=(X_val, y_price_val), epochs=5, batch_size=64, verbose=0)
    
    loss, mae = model_reg.evaluate(X_test, y_price_test, verbose=0)
    print(f"NN Price - Test MSE: {loss:.2f}, Test MAE: {mae:.2f}")
    
    print("\nTraining NN Classifier (Booking)...")
    model_clf = Sequential([
        Dense(64, activation='relu', input_dim=input_dim),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model_clf.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    history_clf = model_clf.fit(X_train, y_booked_train, validation_data=(X_val, y_booked_val), epochs=5, batch_size=64, verbose=0)
    
    loss, acc = model_clf.evaluate(X_test, y_booked_test, verbose=0)
    print(f"NN Booking - Test Loss: {loss:.4f}, Test Acc: {acc:.4f}")

    plot_history(history_reg, "Price Regression", "logs/nn_price_history.png")
    plot_history(history_clf, "Booking Classification", "logs/nn_booking_history.png")

    return model_reg, model_clf

def plot_history(history, title, save_path):
    # Ensure dir
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f'{title} Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    metric = [k for k in history.history.keys() if k not in ['loss', 'val_loss']][0]
    plt.plot(history.history[metric], label=f'Train {metric}')
    plt.plot(history.history[f'val_{metric}'], label=f'Val {metric}')
    plt.title(f'{title} {metric}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

if __name__ == "__main__":
    df = load_data(sample_frac=0.1) # 10% sample
    data = prepare_data(df)
    run_xgboost(data)
    run_nn(data)
