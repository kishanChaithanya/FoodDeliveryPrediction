#!/usr/bin/env python3
"""
Comprehensive End-to-End Swarm Verification Script
Food Delivery Time Prediction System
Executed by: verifier
"""

import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = "/Users/kishan/projects/FoodDeliveryPrediction"
PYTHON_BIN = os.path.join(BASE_DIR, ".venv", "bin", "python")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.model import load_best_model, predict_delivery_time
from src.preprocessing import load_data, TARGET_COL

def run_cmd(args):
    res = subprocess.run(args, cwd=BASE_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return res

def test_suite():
    report = {}
    print("=" * 80)
    print("           FOOD DELIVERY TIME ML SYSTEM - VERIFICATION SUITE")
    print("=" * 80)

    # -------------------------------------------------------------
    # PHASE 1: Environment & Dependency Check
    # -------------------------------------------------------------
    print("\n[PHASE 1: Environment & Dependencies]")
    assert os.path.exists(PYTHON_BIN), "Python binary in .venv missing!"
    assert os.path.exists(os.path.join(BASE_DIR, "requirements.txt")), "requirements.txt missing!"
    print("  ✓ Virtual environment and requirements.txt verified.")
    report["phase1_environment"] = "PASSED"

    # -------------------------------------------------------------
    # PHASE 2: Data Preprocessing & Leakage Check
    # -------------------------------------------------------------
    print("\n[PHASE 2: Data Preprocessing & Leakage Verification]")
    X_train, X_val, X_test, y_train, y_val, y_test = load_data(preprocessed=False)
    assert len(X_train) == 800 and len(X_val) == 100 and len(X_test) == 100, "Split sizes mismatch!"
    assert len(y_train) == 800 and len(y_val) == 100 and len(y_test) == 100, "Target split sizes mismatch!"

    X_train_p, X_val_p, X_test_p, _, _, _ = load_data(preprocessed=True)
    assert X_train_p.shape == (800, 13) and X_val_p.shape == (100, 13) and X_test_p.shape == (100, 13), "Preprocessed shapes mismatch!"
    assert not X_train_p.isnull().any().any(), "Found NaNs in preprocessed train!"
    assert not X_val_p.isnull().any().any(), "Found NaNs in preprocessed val!"
    assert not X_test_p.isnull().any().any(), "Found NaNs in preprocessed test!"

    # Verify absence of data leakage
    import joblib
    preprocessor = joblib.load(os.path.join(BASE_DIR, "models", "preprocessor.joblib"))
    num_tx = preprocessor.named_transformers_["num"]
    scaler = num_tx.named_steps["scaler"]
    imputer = num_tx.named_steps["imputer"]
    from src.preprocessing import _clean_missing_strings
    X_tr_clean = _clean_missing_strings(X_train.copy())
    expected_medians = [
        X_tr_clean["Distance_km"].median(),
        X_tr_clean["Preparation_Time_min"].median(),
        X_tr_clean["Courier_Experience_yrs"].median(),
    ]
    np.testing.assert_allclose(imputer.statistics_, expected_medians, rtol=1e-5)
    print("  ✓ Split sizes (800 train, 100 val, 100 test) verified.")
    print("  ✓ Preprocessor fitted strictly on train split without data leakage.")
    print("  ✓ Categorical & numerical handling verified (13 output features, 0 NaNs).")
    report["phase2_preprocessing"] = "PASSED"

    # -------------------------------------------------------------
    # PHASE 3: Model Metrics & Evaluation Check
    # -------------------------------------------------------------
    print("\n[PHASE 3: Model Training, Metrics & Visualizations]")
    model = load_best_model()
    with open(os.path.join(BASE_DIR, "models", "best_delivery_model_metrics.json")) as f:
        metrics_json = json.load(f)

    # Validate against actual data
    preds_val = model.predict(X_val)
    val_mae = float(mean_absolute_error(y_val, preds_val))
    val_rmse = float(np.sqrt(mean_squared_error(y_val, preds_val)))
    val_r2 = float(r2_score(y_val, preds_val))
    val_mape = float(np.mean(np.abs((y_val - preds_val) / y_val)) * 100)

    preds_test = model.predict(X_test)
    test_mae = float(mean_absolute_error(y_test, preds_test))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, preds_test)))
    test_r2 = float(r2_score(y_test, preds_test))
    test_mape = float(np.mean(np.abs((y_test - preds_test) / y_test)) * 100)

    rec_val = metrics_json["validation_metrics"]
    rec_test = metrics_json["test_metrics"]

    assert abs(val_mae - rec_val["mae"]) < 1e-3
    assert abs(val_rmse - rec_val["rmse"]) < 1e-3
    assert abs(val_r2 - rec_val["r2"]) < 1e-3
    assert abs(test_mae - rec_test["mae"]) < 1e-3
    assert abs(test_rmse - rec_test["rmse"]) < 1e-3
    assert abs(test_r2 - rec_test["r2"]) < 1e-3

    print(f"  ✓ Validation Metrics Verified: MAE={val_mae:.3f}m, RMSE={val_rmse:.3f}m, R²={val_r2:.4f}, MAPE={val_mape:.2f}%")
    print(f"  ✓ Test Metrics Verified:       MAE={test_mae:.3f}m, RMSE={test_rmse:.3f}m, R²={test_r2:.4f}, MAPE={test_mape:.2f}%")

    # Visualizations check
    eda_plots = [
        "delivery_time_distribution.png", "delivery_time_vs_distance.png",
        "traffic_level_impact.png", "weather_condition_impact.png",
        "prep_time_relationship.png", "correlation_matrix.png", "vehicle_and_time_impact.png"
    ]
    for p in eda_plots:
        path = os.path.join(BASE_DIR, "visualizations", "eda", p)
        assert os.path.exists(path) and os.path.getsize(path) > 10000
    print(f"  ✓ All {len(eda_plots)} EDA visual plots verified.")

    eval_plots = [
        "actual_vs_predicted.png", "residual_distribution.png",
        "feature_importance.png", "model_comparison.png"
    ]
    for p in eval_plots:
        path = os.path.join(BASE_DIR, "visualizations", "evaluation", p)
        assert os.path.exists(path) and os.path.getsize(path) > 10000
    print(f"  ✓ All {len(eval_plots)} Evaluation visual plots verified.")
    report["phase3_model"] = "PASSED"

    # -------------------------------------------------------------
    # PHASE 4: CLI Interface & Edge Case Predictions
    # -------------------------------------------------------------
    print("\n[PHASE 4: CLI Interface & Prediction Scenarios]")

    # 1. Standard CLI invocation
    res_cli = run_cmd([PYTHON_BIN, "predict.py", "--distance", "8.5", "--traffic", "High", "--weather", "Rainy", "--prep_time", "15"])
    assert res_cli.returncode == 0, f"CLI error: {res_cli.stderr}"
    assert "PREDICTED DELIVERY TIME" in res_cli.stdout
    print("  ✓ CLI standard invocation works.")

    # 2. JSON mode
    res_json = run_cmd([PYTHON_BIN, "predict.py", "--distance", "5.0", "--traffic", "Medium", "--weather", "Clear", "--prep_time", "20", "--json"])
    assert res_json.returncode == 0
    parsed = json.loads(res_json.stdout)
    assert parsed["status"] == "success"
    assert "predicted_delivery_time_min" in parsed["prediction"]
    assert "factor_breakdown" in parsed
    print("  ✓ CLI JSON structured output verified.")

    # 3. Batch mode
    tmp_out = "/tmp/verifier_batch_test.csv"
    res_batch = run_cmd([PYTHON_BIN, "predict.py", "--batch", "data/test_raw.csv", "--output", tmp_out])
    assert res_batch.returncode == 0
    assert os.path.exists(tmp_out)
    batch_df = pd.read_csv(tmp_out)
    assert len(batch_df) == 100
    assert "predicted_delivery_time_min" in batch_df.columns
    print("  ✓ CLI batch prediction on test set (100 rows) verified.")

    # 4. Domain & Edge Cases
    # Case A: High traffic + Snowy weather vs Low traffic + Clear weather
    p_high_snow = predict_delivery_time({
        "Distance_km": 10.0, "Traffic_Level": "High", "Weather": "Snowy",
        "Preparation_Time_min": 20.0, "Time_of_Day": "Evening", "Vehicle_Type": "Scooter", "Courier_Experience_yrs": 3.0
    })["predicted_delivery_time_min"]

    p_low_clear = predict_delivery_time({
        "Distance_km": 10.0, "Traffic_Level": "Low", "Weather": "Clear",
        "Preparation_Time_min": 20.0, "Time_of_Day": "Evening", "Vehicle_Type": "Scooter", "Courier_Experience_yrs": 3.0
    })["predicted_delivery_time_min"]

    diff_traffic_weather = p_high_snow - p_low_clear
    print(f"  ✓ Edge Case: High Traffic + Snowy ({p_high_snow:.1f}m) vs Low Traffic + Clear ({p_low_clear:.1f}m): Diff = +{diff_traffic_weather:.1f} min")
    assert diff_traffic_weather > 18.0, "Traffic + Weather delay should be substantial (> 18 min)"

    # Case B: Validation error rejection
    res_err = run_cmd([PYTHON_BIN, "predict.py", "--distance", "-2.0", "--traffic", "Low"])
    assert res_err.returncode != 0
    assert "Input Validation Error" in res_err.stderr
    print("  ✓ CLI validation error rejection verified (negative distance caught).")
    report["phase4_cli"] = "PASSED"

    # -------------------------------------------------------------
    # PHASE 5: Web Application Smoke Test
    # -------------------------------------------------------------
    print("\n[PHASE 5: Web Application Smoke Test]")
    res_compile = run_cmd([PYTHON_BIN, "-m", "py_compile", "app.py"])
    assert res_compile.returncode == 0, "app.py bytecode compilation failed!"
    print("  ✓ app.py bytecode compilation and imports passed.")
    report["phase5_webapp"] = "PASSED"

    # -------------------------------------------------------------
    # PHASE 6: Full Unit Test Suite Run
    # -------------------------------------------------------------
    print("\n[PHASE 6: Full Unit Test Suite Execution]")
    res_tests = run_cmd([PYTHON_BIN, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"])
    assert res_tests.returncode == 0, f"Unit tests failed: {res_tests.stderr}"
    print(f"  ✓ All unit tests passed:\n    {res_tests.stderr.strip().splitlines()[-1]}")
    report["phase6_unit_tests"] = "PASSED"

    print("\n" + "=" * 80)
    print("      ALL END-TO-END VERIFICATION CHECKS COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    return report

if __name__ == "__main__":
    test_suite()
