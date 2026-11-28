#!/usr/bin/env python3
"""
Unit tests for the CLI prediction script and application utilities.
"""

import json
import os
import subprocess
import sys
import unittest

PROJECT_ROOT = "/Users/kishan/projects/FoodDeliveryPrediction"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from predict import (
    VALID_TIME_OF_DAY,
    VALID_TRAFFIC,
    VALID_VEHICLE,
    VALID_WEATHER,
    compute_factor_breakdown,
    normalize_category,
    validate_numeric,
)
from src.model import load_best_model, predict_delivery_time

PYTHON_BIN = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
PREDICT_SCRIPT = os.path.join(PROJECT_ROOT, "predict.py")


class TestPredictionCLI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = load_best_model()

    def test_normalize_category_valid(self):
        """Tests case-insensitive category matching."""
        self.assertEqual(normalize_category("low", VALID_TRAFFIC, "traffic"), "Low")
        self.assertEqual(normalize_category("MEDIUM", VALID_TRAFFIC, "traffic"), "Medium")
        self.assertEqual(normalize_category("high", VALID_TRAFFIC, "traffic"), "High")
        self.assertEqual(normalize_category("rainy", VALID_WEATHER, "weather"), "Rainy")
        self.assertEqual(normalize_category("snowy", VALID_WEATHER, "weather"), "Snowy")
        self.assertEqual(normalize_category("bike", VALID_VEHICLE, "vehicle"), "Bike")
        self.assertEqual(normalize_category("night", VALID_TIME_OF_DAY, "time_of_day"), "Night")

    def test_normalize_category_invalid(self):
        """Tests that invalid category values raise ValueError."""
        with self.assertRaises(ValueError):
            normalize_category("tornado", VALID_WEATHER, "weather")

        with self.assertRaises(ValueError):
            normalize_category("extreme", VALID_TRAFFIC, "traffic")

    def test_validate_numeric(self):
        """Tests numeric bounds validation."""
        self.assertEqual(validate_numeric("8.5", "distance", min_val=0.01), 8.5)
        self.assertEqual(validate_numeric(15, "prep_time", min_val=0.0), 15.0)

        with self.assertRaises(ValueError):
            validate_numeric("-1.0", "distance", min_val=0.01)

        with self.assertRaises(ValueError):
            validate_numeric("not-a-number", "prep_time")

    def test_factor_breakdown(self):
        """Tests calculation and consistency of linear factor breakdown."""
        order = {
            "Distance_km": 10.0,
            "Traffic_Level": "High",
            "Weather": "Snowy",
            "Preparation_Time_min": 20.0,
            "Time_of_Day": "Evening",
            "Vehicle_Type": "Scooter",
            "Courier_Experience_yrs": 2.0,
        }
        breakdown = compute_factor_breakdown(order, model=self.model)
        self.assertIn("baseline_intercept_min", breakdown)
        self.assertIn("distance_impact_min", breakdown)
        self.assertIn("preparation_impact_min", breakdown)
        self.assertIn("traffic_impact_min", breakdown)
        self.assertIn("weather_impact_min", breakdown)

        # High traffic and snowy weather should produce positive delays
        self.assertGreater(breakdown["traffic_impact_min"], 0.0)
        self.assertGreater(breakdown["weather_impact_min"], 0.0)

    def test_cli_single_prediction_text(self):
        """Tests CLI command with text formatted output."""
        cmd = [
            PYTHON_BIN,
            PREDICT_SCRIPT,
            "--distance", "8.5",
            "--traffic", "High",
            "--weather", "Rainy",
            "--prep_time", "15",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("FOOD DELIVERY TIME PREDICTION SERVICE", result.stdout)
        self.assertIn("PREDICTED DELIVERY TIME:", result.stdout)
        self.assertIn("Confidence Range:", result.stdout)
        self.assertIn("Factor Impact Breakdown", result.stdout)

    def test_cli_single_prediction_json(self):
        """Tests CLI command with JSON output."""
        cmd = [
            PYTHON_BIN,
            PREDICT_SCRIPT,
            "--distance", "5.0",
            "--traffic", "Low",
            "--weather", "Clear",
            "--prep_time", "10",
            "--json",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        data = json.loads(result.stdout)
        self.assertEqual(data["status"], "success")
        self.assertIn("prediction", data)
        self.assertIn("factor_breakdown", data)
        pred_time = data["prediction"]["predicted_delivery_time_min"]
        self.assertGreater(pred_time, 15.0)
        self.assertLess(pred_time, 60.0)

    def test_cli_validation_failure(self):
        """Tests CLI rejection of invalid input."""
        cmd = [
            PYTHON_BIN,
            PREDICT_SCRIPT,
            "--distance", "-5.0",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Input Validation Error", result.stderr)

    def test_cli_batch_prediction(self):
        """Tests CLI batch prediction on test dataset."""
        test_csv = os.path.join(PROJECT_ROOT, "data", "test_raw.csv")
        out_csv = "/tmp/test_cli_batch_out.csv"
        cmd = [
            PYTHON_BIN,
            PREDICT_SCRIPT,
            "--batch", test_csv,
            "--output", out_csv,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("Batch Prediction Summary:", result.stdout)
        self.assertTrue(os.path.exists(out_csv))


if __name__ == "__main__":
    unittest.main()
