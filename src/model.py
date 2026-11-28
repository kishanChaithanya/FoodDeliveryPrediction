#!/usr/bin/env python3
"""
Model Inference & Utility Module for Food Delivery Time Prediction.
Provides standardized loading, single/batch prediction, confidence intervals,
and metric retrieval utilities.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = "/Users/kishan/projects/FoodDeliveryPrediction"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import (
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    NOMINAL_CATEGORIES,
    TARGET_COL
)

DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_delivery_model.joblib")
DEFAULT_METRICS_PATH = os.path.join(PROJECT_ROOT, "models", "best_delivery_model_metrics.json")
DEFAULT_COMPARISON_PATH = os.path.join(PROJECT_ROOT, "models", "model_comparison.json")


def load_best_model(model_path=None):
    """
    Loads the trained end-to-end Pipeline artifact.
    The returned pipeline accepts raw DataFrames with original feature columns.
    """
    path = model_path or DEFAULT_MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model artifact not found at: {path}")
    return joblib.load(path)


def load_evaluation_metrics(metrics_path=None):
    """Loads evaluation metrics JSON."""
    path = metrics_path or DEFAULT_METRICS_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Evaluation metrics not found at: {path}")
    with open(path, "r") as f:
        return json.load(f)


def load_model_comparison(comparison_path=None):
    """Loads model benchmark comparison JSON."""
    path = comparison_path or DEFAULT_COMPARISON_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model comparison not found at: {path}")
    with open(path, "r") as f:
        return json.load(f)


def format_input(input_data):
    """
    Converts a single dict, list of dicts, or DataFrame into a standardized DataFrame.
    """
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, list):
        df = pd.DataFrame(input_data)
    elif isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
    else:
        raise TypeError("Input must be a dict, list of dicts, or pandas DataFrame.")

    # Ensure required feature columns exist (fill missing with None if omitted)
    all_required_cols = NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_CATEGORIES
    for col in all_required_cols:
        if col not in df.columns:
            df[col] = None

    return df


def predict_delivery_time(input_data, model=None, return_interval=True, confidence_level=0.90):
    """
    Predicts delivery time in minutes given raw input features.
    
    Parameters:
    - input_data: dict, list of dicts, or pandas DataFrame
    - model: loaded Pipeline object (optional, loaded from disk if None)
    - return_interval: bool, whether to include prediction intervals (based on residual std)
    - confidence_level: float, e.g. 0.90 or 0.95
    
    Returns:
    - If single dict: dict with prediction and optional interval
    - If batch: list of dicts or DataFrame with predictions
    """
    if model is None:
        model = load_best_model()

    df_input = format_input(input_data)
    predictions = model.predict(df_input)

    # Residual standard deviation from test/validation set (approx ~7.35 min)
    # 90% confidence z = 1.645, 95% confidence z = 1.96
    z_score = 1.645 if confidence_level <= 0.90 else 1.96
    margin = z_score * 7.358  # based on validation RMSE

    results = []
    for pred in predictions:
        pred_val = float(pred)
        # Delivery time cannot be negative; minimum bound ~5 minutes
        bounded_pred = max(5.0, round(pred_val, 1))
        lower_bound = max(5.0, round(pred_val - margin, 1))
        upper_bound = round(pred_val + margin, 1)

        res = {
            "predicted_delivery_time_min": bounded_pred,
            "unit": "minutes"
        }
        if return_interval:
            res["confidence_interval"] = {
                "lower_bound_min": lower_bound,
                "upper_bound_min": upper_bound,
                "confidence_level": f"{int(confidence_level * 100)}%"
            }
        results.append(res)

    if isinstance(input_data, dict):
        return results[0]
    return results
