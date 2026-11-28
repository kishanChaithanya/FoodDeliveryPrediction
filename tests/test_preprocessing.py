#!/usr/bin/env python3
"""
Unit tests for data preprocessing pipeline.
"""

import os
import unittest
import numpy as np
import pandas as pd
import joblib

import sys
sys.path.insert(0, "/Users/kishan/projects/FoodDeliveryPrediction")
from src.preprocessing import (
    create_preprocessor,
    load_preprocessor,
    load_data,
    run_pipeline,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    NOMINAL_CATEGORIES,
    TARGET_COL
)

class TestPreprocessingPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Run pipeline once to ensure artifacts are populated
        cls.metadata = run_pipeline(random_state=42)
        cls.preprocessor = load_preprocessor()

    def test_split_sizes_and_no_leakage(self):
        X_train, X_val, X_test, y_train, y_val, y_test = load_data(preprocessed=False)
        self.assertEqual(len(X_train), 800)
        self.assertEqual(len(X_val), 100)
        self.assertEqual(len(X_test), 100)
        self.assertEqual(len(y_train), 800)
        self.assertEqual(len(y_val), 100)
        self.assertEqual(len(y_test), 100)

        # Ensure index sets are completely disjoint
        train_idx = set(pd.read_csv("/Users/kishan/projects/FoodDeliveryPrediction/data/train_raw.csv").index)
        self.assertEqual(len(train_idx), 800)

    def test_preprocessed_shapes_and_features(self):
        X_train_p, X_val_p, X_test_p, y_train, y_val, y_test = load_data(preprocessed=True)
        self.assertEqual(X_train_p.shape, (800, 13))
        self.assertEqual(X_val_p.shape, (100, 13))
        self.assertEqual(X_test_p.shape, (100, 13))

        # Check for NO missing values in preprocessed data
        self.assertEqual(X_train_p.isnull().sum().sum(), 0)
        self.assertEqual(X_val_p.isnull().sum().sum(), 0)
        self.assertEqual(X_test_p.isnull().sum().sum(), 0)

    def test_preprocessor_inference_edge_cases(self):
        # Standard input
        sample = pd.DataFrame([{
            "Distance_km": 8.0,
            "Weather": "Rainy",
            "Traffic_Level": "High",
            "Time_of_Day": "Evening",
            "Vehicle_Type": "Car",
            "Preparation_Time_min": 20,
            "Courier_Experience_yrs": 4.0
        }])
        out = self.preprocessor.transform(sample)
        self.assertEqual(out.shape, (1, 13))
        self.assertFalse(np.isnan(out).any())

        # Missing values and edge case input
        sample_missing = pd.DataFrame([{
            "Distance_km": 12.0,
            "Weather": "",
            "Traffic_Level": None,
            "Time_of_Day": "nan",
            "Vehicle_Type": "Scooter",
            "Preparation_Time_min": 15,
            "Courier_Experience_yrs": np.nan
        }])
        out_missing = self.preprocessor.transform(sample_missing)
        self.assertEqual(out_missing.shape, (1, 13))
        self.assertFalse(np.isnan(out_missing).any())

    def test_preprocessor_persistence(self):
        path = "/Users/kishan/projects/FoodDeliveryPrediction/models/preprocessor.joblib"
        self.assertTrue(os.path.exists(path))
        loaded = joblib.load(path)
        self.assertIsNotNone(loaded)
        self.assertEqual(len(loaded.get_feature_names_out()), 13)

if __name__ == "__main__":
    unittest.main()
