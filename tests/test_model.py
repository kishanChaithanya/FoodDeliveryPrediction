#!/usr/bin/env python3
"""
Unit tests for Model Training, Evaluation, and Inference Pipeline.
"""

import os
import sys
import json
import unittest
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline

PROJECT_ROOT = "/Users/kishan/projects/FoodDeliveryPrediction"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model import (
    load_best_model,
    load_evaluation_metrics,
    load_model_comparison,
    predict_delivery_time,
    DEFAULT_MODEL_PATH,
    DEFAULT_METRICS_PATH
)
from src.preprocessing import NUMERIC_FEATURES, ORDINAL_FEATURES, NOMINAL_CATEGORIES


class TestModelPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = load_best_model()
        cls.metrics = load_evaluation_metrics()
        cls.comparison = load_model_comparison()

    def test_pipeline_structure(self):
        """Verifies pipeline components and structure."""
        self.assertIsInstance(self.model, Pipeline)
        self.assertIn("preprocessor", self.model.named_steps)
        self.assertIn("regressor", self.model.named_steps)

    def test_single_prediction_consistency(self):
        """Tests standard prediction output."""
        sample = {
            "Distance_km": 5.0,
            "Weather": "Clear",
            "Traffic_Level": "Medium",
            "Time_of_Day": "Evening",
            "Vehicle_Type": "Scooter",
            "Preparation_Time_min": 15,
            "Courier_Experience_yrs": 3.0
        }
        res = predict_delivery_time(sample, model=self.model)
        self.assertIn("predicted_delivery_time_min", res)
        self.assertIn("confidence_interval", res)
        pred_time = res["predicted_delivery_time_min"]
        self.assertGreater(pred_time, 10.0)
        self.assertLess(pred_time, 90.0)

        # Check confidence interval bounds
        ci = res["confidence_interval"]
        self.assertLessEqual(ci["lower_bound_min"], pred_time)
        self.assertGreaterEqual(ci["upper_bound_min"], pred_time)

    def test_domain_heuristics_directionality(self):
        """
        Validates model logic:
        1. Higher distance should predict strictly longer delivery time.
        2. High traffic should predict longer delivery time than Low traffic.
        3. Snowy weather should predict longer delivery time than Clear weather.
        """
        base = {
            "Distance_km": 5.0,
            "Weather": "Clear",
            "Traffic_Level": "Low",
            "Time_of_Day": "Afternoon",
            "Vehicle_Type": "Bike",
            "Preparation_Time_min": 15,
            "Courier_Experience_yrs": 3.0
        }

        # 1. Distance check
        far = base.copy()
        far["Distance_km"] = 18.0
        pred_base = predict_delivery_time(base, model=self.model)["predicted_delivery_time_min"]
        pred_far = predict_delivery_time(far, model=self.model)["predicted_delivery_time_min"]
        self.assertGreater(pred_far, pred_base + 10.0, "Longer distance must increase predicted delivery time.")

        # 2. Traffic check
        high_traffic = base.copy()
        high_traffic["Traffic_Level"] = "High"
        pred_traffic = predict_delivery_time(high_traffic, model=self.model)["predicted_delivery_time_min"]
        self.assertGreater(pred_traffic, pred_base, "High traffic must increase predicted delivery time.")

        # 3. Weather check
        snowy = base.copy()
        snowy["Weather"] = "Snowy"
        pred_snowy = predict_delivery_time(snowy, model=self.model)["predicted_delivery_time_min"]
        self.assertGreater(pred_snowy, pred_base, "Snowy weather must increase predicted delivery time.")

    def test_missing_values_and_robustness(self):
        """Verifies pipeline handles missing fields without errors."""
        incomplete = {
            "Distance_km": 7.5,
            "Preparation_Time_min": 12
            # All other fields omitted
        }
        res = predict_delivery_time(incomplete, model=self.model)
        self.assertGreater(res["predicted_delivery_time_min"], 0)

        # Null / empty string values
        messy = {
            "Distance_km": 10.0,
            "Weather": "",
            "Traffic_Level": None,
            "Time_of_Day": "nan",
            "Vehicle_Type": None,
            "Preparation_Time_min": 20,
            "Courier_Experience_yrs": np.nan
        }
        res_messy = predict_delivery_time(messy, model=self.model)
        self.assertGreater(res_messy["predicted_delivery_time_min"], 0)

    def test_batch_prediction(self):
        """Verifies batch inference on multiple inputs."""
        batch = [
            {"Distance_km": 2.0, "Weather": "Clear", "Traffic_Level": "Low", "Preparation_Time_min": 10},
            {"Distance_km": 15.0, "Weather": "Rainy", "Traffic_Level": "High", "Preparation_Time_min": 25}
        ]
        results = predict_delivery_time(batch, model=self.model)
        self.assertEqual(len(results), 2)
        self.assertGreater(results[1]["predicted_delivery_time_min"], results[0]["predicted_delivery_time_min"])

    def test_evaluation_metrics_thresholds(self):
        """Validates that final model metrics meet performance criteria."""
        val = self.metrics["validation_metrics"]
        test = self.metrics["test_metrics"]

        # Validation set thresholds
        self.assertLess(val["mae"], 6.5, "Validation MAE should be < 6.5 min")
        self.assertLess(val["rmse"], 8.5, "Validation RMSE should be < 8.5 min")
        self.assertGreater(val["r2"], 0.80, "Validation R² should be > 0.80")
        self.assertLess(val["mape"], 12.0, "Validation MAPE should be < 12%")

        # Test set thresholds
        self.assertLess(test["mae"], 7.5, "Test MAE should be < 7.5 min")
        self.assertGreater(test["r2"], 0.70, "Test R² should be > 0.70")

    def test_visualization_files_exist(self):
        """Verifies all required visualization artifacts were generated and non-empty."""
        eval_dir = os.path.join(PROJECT_ROOT, "visualizations", "evaluation")
        required_plots = [
            "actual_vs_predicted.png",
            "residual_distribution.png",
            "feature_importance.png",
            "model_comparison.png"
        ]
        for plot_name in required_plots:
            plot_path = os.path.join(eval_dir, plot_name)
            self.assertTrue(os.path.exists(plot_path), f"Missing plot: {plot_name}")
            self.assertGreater(os.path.getsize(plot_path), 10000, f"Plot file too small: {plot_name}")


if __name__ == "__main__":
    unittest.main()
