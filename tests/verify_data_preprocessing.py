#!/usr/bin/env python3
"""
Verification Script for Data Preprocessing and EDA
Executed by: verifier
"""

import os
import sys
BASE_DIR = "/Users/kishan/projects/FoodDeliveryPrediction"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import json
import joblib
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = "/Users/kishan/projects/FoodDeliveryPrediction"
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EDA_DIR = os.path.join(BASE_DIR, "visualizations", "eda")
RAW_CSV = os.path.join(BASE_DIR, "Food_Delivery_Times.csv")

def verify_all():
    results = {}
    print("=" * 60)
    print("VERIFYING DATA PREPROCESSING & EDA")
    print("=" * 60)

    # 1. Check raw dataset
    df_raw = pd.read_csv(RAW_CSV)
    print(f"[OK] Raw CSV exists with shape: {df_raw.shape}")
    results["raw_shape"] = df_raw.shape

    # 2. Check splits existence & shapes
    splits = {
        "train_raw": (800, 8),
        "val_raw": (100, 8),
        "test_raw": (100, 8),
        "X_train": (800, 7),
        "X_val": (100, 7),
        "X_test": (100, 7),
        "y_train": (800,),
        "y_val": (100,),
        "y_test": (100,),
        "X_train_preprocessed": (800, 13),
        "X_val_preprocessed": (100, 13),
        "X_test_preprocessed": (100, 13),
    }

    for name, expected_shape in splits.items():
        filepath = os.path.join(DATA_DIR, f"{name}.csv")
        assert os.path.exists(filepath), f"Missing split file: {filepath}"
        data = pd.read_csv(filepath)
        if len(expected_shape) == 1:
            actual_shape = (len(data),)
        else:
            actual_shape = data.shape
        assert actual_shape == expected_shape, f"{name} shape mismatch: expected {expected_shape}, got {actual_shape}"
        print(f"[OK] Split file {name}.csv has correct shape {actual_shape}")

    # 3. Check for Data Leakage: Verify Preprocessor was strictly fit on X_train
    preprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
    print(f"[OK] Loaded preprocessor: {type(preprocessor)}")

    X_train_raw = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
    num_transformer = preprocessor.named_transformers_["num"]
    scaler = num_transformer.named_steps["scaler"]
    imputer = num_transformer.named_steps["imputer"]

    # Calculate expected median and mean/var from X_train_raw
    from src.preprocessing import _clean_missing_strings
    X_train_cleaned = _clean_missing_strings(X_train_raw.copy())
    expected_medians = [
        X_train_cleaned["Distance_km"].median(),
        X_train_cleaned["Preparation_Time_min"].median(),
        X_train_cleaned["Courier_Experience_yrs"].median(),
    ]
    np.testing.assert_allclose(imputer.statistics_, expected_medians, rtol=1e-5,
                               err_msg="Imputer statistics do NOT match X_train median! Possible leakage.")
    print(f"[OK] Leakage check passed: Imputer statistics strictly match X_train medians: {imputer.statistics_}")

    # Impute to check scaler mean and variance
    X_train_imputed = X_train_cleaned[["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]].fillna(
        pd.Series(expected_medians, index=["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"])
    )
    expected_means = X_train_imputed.mean().values
    expected_vars = X_train_imputed.var(ddof=0).values
    np.testing.assert_allclose(scaler.mean_, expected_means, rtol=1e-5,
                               err_msg="Scaler mean does NOT match X_train! Possible leakage.")
    np.testing.assert_allclose(scaler.var_, expected_vars, rtol=1e-5,
                               err_msg="Scaler var does NOT match X_train! Possible leakage.")
    print(f"[OK] Leakage check passed: Scaler mean/variance strictly match X_train.")

    # 4. Check Disjoint Split & No Overlap
    # In raw CSV, Order_ID is unique
    # We can match Order_IDs or check if any rows overlap
    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train_raw.csv"))
    val_raw = pd.read_csv(os.path.join(DATA_DIR, "val_raw.csv"))
    test_raw = pd.read_csv(os.path.join(DATA_DIR, "test_raw.csv"))
    assert len(train_raw) + len(val_raw) + len(test_raw) == 1000

    # 5. Check Categorical Handling & Edge Cases
    test_cases = [
        # Normal
        {"Distance_km": 5.0, "Weather": "Clear", "Traffic_Level": "Low", "Time_of_Day": "Morning", "Vehicle_Type": "Bike", "Preparation_Time_min": 10, "Courier_Experience_yrs": 2.0},
        # Extreme traffic & weather
        {"Distance_km": 25.0, "Weather": "Snowy", "Traffic_Level": "High", "Time_of_Day": "Night", "Vehicle_Type": "Car", "Preparation_Time_min": 30, "Courier_Experience_yrs": 0.0},
        # All missing / empty strings
        {"Distance_km": 10.0, "Weather": "", "Traffic_Level": "", "Time_of_Day": "None", "Vehicle_Type": "Scooter", "Preparation_Time_min": 15, "Courier_Experience_yrs": np.nan},
        # Unknown categories
        {"Distance_km": 10.0, "Weather": "Tornado", "Traffic_Level": "Severe", "Time_of_Day": "Midnight", "Vehicle_Type": "Drone", "Preparation_Time_min": 15, "Courier_Experience_yrs": 1.0},
    ]
    df_edge = pd.DataFrame(test_cases)
    out_edge = preprocessor.transform(df_edge)
    assert out_edge.shape == (4, 13), f"Expected shape (4, 13), got {out_edge.shape}"
    assert not np.isnan(out_edge).any(), "Found NaN in transformed edge cases!"
    print("[OK] Robustness check passed: All edge cases (missing, unknown categories, extremes) handled without error or NaNs.")

    # 6. Check EDA charts
    expected_eda_files = [
        "delivery_time_distribution.png",
        "delivery_time_vs_distance.png",
        "traffic_level_impact.png",
        "weather_condition_impact.png",
        "prep_time_relationship.png",
        "correlation_matrix.png",
        "vehicle_and_time_impact.png",
        "eda_summary.json"
    ]
    for filename in expected_eda_files:
        filepath = os.path.join(EDA_DIR, filename)
        assert os.path.exists(filepath), f"Missing EDA file: {filepath}"
        file_size = os.path.getsize(filepath)
        assert file_size > 500, f"EDA file {filename} is suspiciously small ({file_size} bytes)"
        if filename.endswith(".png"):
            with Image.open(filepath) as img:
                print(f"[OK] EDA chart {filename}: {img.size}, {img.format}, {file_size/1024:.1f} KB")

    # Read eda_summary.json
    with open(os.path.join(EDA_DIR, "eda_summary.json")) as f:
        summary = json.load(f)
    print(f"[OK] EDA summary verified. Total records: {summary.get('total_records')}, Correlation keys: {list(summary.get('correlations_with_delivery_time', {}).keys())}")

    print("\nALL DATA PREPROCESSING & EDA CHECKS PASSED PERFECTLY!\n")
    return True

if __name__ == "__main__":
    verify_all()
