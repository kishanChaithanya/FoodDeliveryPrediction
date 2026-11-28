#!/usr/bin/env python3
"""
Verification Script for Model Training, Evaluation & Visualizations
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.model import load_best_model, predict_delivery_time
from src.preprocessing import load_data, TARGET_COL

MODELS_DIR = os.path.join(BASE_DIR, "models")
EVAL_DIR = os.path.join(BASE_DIR, "visualizations", "evaluation")

def mean_absolute_percentage_error(y_true, y_pred):
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

def verify_model():
    print("=" * 60)
    print("VERIFYING MODEL TRAINING, METRICS & EVALUATION")
    print("=" * 60)

    # 1. Load Model Pipeline
    model = load_best_model()
    print(f"[OK] Model pipeline loaded successfully: {model}")
    assert hasattr(model, "predict"), "Model does not have predict method!"

    # 2. Independent Metric Recalculation
    X_train_raw = pd.read_csv(os.path.join(BASE_DIR, "data", "X_train.csv"))
    y_train = pd.read_csv(os.path.join(BASE_DIR, "data", "y_train.csv"))[TARGET_COL]
    X_val_raw = pd.read_csv(os.path.join(BASE_DIR, "data", "X_val.csv"))
    y_val = pd.read_csv(os.path.join(BASE_DIR, "data", "y_val.csv"))[TARGET_COL]
    X_test_raw = pd.read_csv(os.path.join(BASE_DIR, "data", "X_test.csv"))
    y_test = pd.read_csv(os.path.join(BASE_DIR, "data", "y_test.csv"))[TARGET_COL]

    with open(os.path.join(MODELS_DIR, "best_delivery_model_metrics.json")) as f:
        recorded_metrics = json.load(f)

    for split_name, X_split, y_split, recorded_key in [
        ("Validation", X_val_raw, y_val, "validation_metrics"),
        ("Test", X_test_raw, y_test, "test_metrics"),
    ]:
        preds = model.predict(X_split)
        mae = float(mean_absolute_error(y_split, preds))
        rmse = float(np.sqrt(mean_squared_error(y_split, preds)))
        r2 = float(r2_score(y_split, preds))
        mape = mean_absolute_percentage_error(y_split, preds)

        rec = recorded_metrics[recorded_key]
        print(f"[{split_name} Metrics Check]")
        print(f"  Calculated: MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}, MAPE={mape:.2f}%")
        print(f"  Recorded:   MAE={rec['mae']:.4f}, RMSE={rec['rmse']:.4f}, R²={rec['r2']:.4f}, MAPE={rec['mape']:.2f}%")

        assert abs(mae - rec["mae"]) < 1e-3, f"{split_name} MAE mismatch!"
        assert abs(rmse - rec["rmse"]) < 1e-3, f"{split_name} RMSE mismatch!"
        assert abs(r2 - rec["r2"]) < 1e-3, f"{split_name} R² mismatch!"
        assert abs(mape - rec["mape"]) < 0.1, f"{split_name} MAPE mismatch!"
        print(f"[OK] {split_name} metrics verified exactly against recorded metrics.")

    # 3. Check Visualizations
    expected_eval_plots = [
        "actual_vs_predicted.png",
        "residual_distribution.png",
        "feature_importance.png",
        "model_comparison.png",
    ]
    for plot_name in expected_eval_plots:
        plot_path = os.path.join(EVAL_DIR, plot_name)
        assert os.path.exists(plot_path), f"Missing plot: {plot_path}"
        size = os.path.getsize(plot_path)
        assert size > 10000, f"Plot {plot_name} too small: {size} bytes"
        with Image.open(plot_path) as img:
            print(f"[OK] Evaluation Plot {plot_name}: {img.size}, {img.format}, {size/1024:.1f} KB")

    # 4. Stress & Directionality Tests
    print("\nRunning Domain Directionality Tests:")
    base_case = {
        "Distance_km": 6.0,
        "Weather": "Clear",
        "Traffic_Level": "Low",
        "Time_of_Day": "Morning",
        "Vehicle_Type": "Bike",
        "Preparation_Time_min": 15,
        "Courier_Experience_yrs": 4.0
    }
    p_base = predict_delivery_time(base_case)["predicted_delivery_time_min"]

    # Increasing distance
    far_case = base_case.copy()
    far_case["Distance_km"] = 18.0
    p_far = predict_delivery_time(far_case)["predicted_delivery_time_min"]
    print(f"  Distance: 6km ({p_base:.1f}m) -> 18km ({p_far:.1f}m) [Diff: +{p_far - p_base:.1f}m]")
    assert p_far > p_base + 10.0, "Distance impact failed!"

    # Traffic impact
    high_traffic = base_case.copy()
    high_traffic["Traffic_Level"] = "High"
    p_high_traffic = predict_delivery_time(high_traffic)["predicted_delivery_time_min"]
    print(f"  Traffic: Low ({p_base:.1f}m) -> High ({p_high_traffic:.1f}m) [Diff: +{p_high_traffic - p_base:.1f}m]")
    assert p_high_traffic > p_base, "Traffic impact failed!"

    # Weather impact
    snowy = base_case.copy()
    snowy["Weather"] = "Snowy"
    p_snowy = predict_delivery_time(snowy)["predicted_delivery_time_min"]
    print(f"  Weather: Clear ({p_base:.1f}m) -> Snowy ({p_snowy:.1f}m) [Diff: +{p_snowy - p_base:.1f}m]")
    assert p_snowy > p_base, "Weather impact failed!"

    # Compound extreme: High traffic + Snowy + Long distance vs Low traffic + Clear + Short distance
    extreme_slow = {
        "Distance_km": 20.0,
        "Weather": "Snowy",
        "Traffic_Level": "High",
        "Time_of_Day": "Evening",
        "Vehicle_Type": "Car",
        "Preparation_Time_min": 30,
        "Courier_Experience_yrs": 0.5
    }
    extreme_fast = {
        "Distance_km": 1.5,
        "Weather": "Clear",
        "Traffic_Level": "Low",
        "Time_of_Day": "Morning",
        "Vehicle_Type": "Scooter",
        "Preparation_Time_min": 5,
        "Courier_Experience_yrs": 5.0
    }
    p_slow = predict_delivery_time(extreme_slow)
    p_fast = predict_delivery_time(extreme_fast)
    print(f"  Extreme Slow: {p_slow['predicted_delivery_time_min']:.1f} min (CI: {p_slow['confidence_interval']['lower_bound_min']} - {p_slow['confidence_interval']['upper_bound_min']})")
    print(f"  Extreme Fast: {p_fast['predicted_delivery_time_min']:.1f} min (CI: {p_fast['confidence_interval']['lower_bound_min']} - {p_fast['confidence_interval']['upper_bound_min']})")
    assert p_slow['predicted_delivery_time_min'] > p_fast['predicted_delivery_time_min'] + 40, "Extreme compound test failed!"

    print("\nALL MODEL VERIFICATION CHECKS PASSED PERFECTLY!\n")
    return True

if __name__ == "__main__":
    verify_model()
