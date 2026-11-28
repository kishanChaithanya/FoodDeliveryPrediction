#!/usr/bin/env python3
"""
Model Building, Hyperparameter Tuning, Evaluation, and Pipeline Export
for Food Delivery Time Prediction.

This module:
1. Benchmarks multiple regression algorithms:
   - Linear Regression
   - Ridge Regression
   - Lasso Regression
   - Random Forest Regressor
   - Gradient Boosting Regressor
   - HistGradientBoosting Regressor
2. Evaluates performance across Train, Validation, and Test sets using:
   - MAE (Mean Absolute Error)
   - RMSE (Root Mean Squared Error)
   - R² Score (Coefficient of Determination)
   - MAPE (Mean Absolute Percentage Error)
3. Performs systematic Hyperparameter Tuning via GridSearchCV with 5-fold CV.
4. Identifies the optimal model and builds an end-to-end inference Pipeline
   (fitted preprocessor + regressor) capable of raw DataFrame input predictions.
5. Generates comprehensive evaluation visualizations:
   - Actual vs. Predicted scatter plot with identity reference
   - Residual distribution & Residuals vs Predicted homoscedasticity plot
   - Feature Importance / Standardized Coefficients chart
   - Benchmark Model Comparison bar chart
6. Exports the serialized pipeline to 'models/best_delivery_model.joblib'
   and full metrics to 'models/best_delivery_model_metrics.json' and
   'models/evaluation_metrics.json'.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

# Set MPLCONFIGDIR before importing matplotlib to avoid permission warnings
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline

PROJECT_ROOT = "/Users/kishan/projects/FoodDeliveryPrediction"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import (
    create_preprocessor,
    load_data,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    NOMINAL_CATEGORIES,
    TARGET_COL
)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
EVAL_DIR = os.path.join(PROJECT_ROOT, "visualizations", "evaluation")


def calculate_metrics(y_true, y_pred):
    """Calculates MAE, RMSE, R2, and MAPE (as percentage)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 2)
    }


def get_baseline_models():
    """Returns dictionary of baseline regression models."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Lasso Regression": Lasso(alpha=0.1, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, random_state=42)
    }


def benchmark_baseline_models(models, X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Fits and evaluates baseline models on train, validation, and test sets.
    """
    results = {}
    print("=" * 80)
    print("BENCHMARKING BASELINE REGRESSION MODELS")
    print("=" * 80)
    print(f"{'Model':<24} | {'Val MAE':<8} | {'Val RMSE':<9} | {'Val R²':<7} | {'Val MAPE':<9} | {'Test R²':<7}")
    print("-" * 80)

    for name, model in models.items():
        model.fit(X_train, y_train)
        train_preds = model.predict(X_train)
        val_preds = model.predict(X_val)
        test_preds = model.predict(X_test)

        train_metrics = calculate_metrics(y_train, train_preds)
        val_metrics = calculate_metrics(y_val, val_preds)
        test_metrics = calculate_metrics(y_test, test_preds)

        results[name] = {
            "model_obj": model,
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics
        }

        print(f"{name:<24} | {val_metrics['mae']:<8.3f} | {val_metrics['rmse']:<9.3f} | {val_metrics['r2']:<7.4f} | {val_metrics['mape']:<8.2f}% | {test_metrics['r2']:<7.4f}")

    print("=" * 80)
    return results


def run_hyperparameter_tuning(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Runs GridSearchCV across multiple candidate model families using 5-fold CV.
    Returns tuned models and their benchmark evaluations.
    """
    print("\n" + "=" * 80)
    print("HYPERPARAMETER TUNING VIA GRIDSEARCH CV (5-FOLD)")
    print("=" * 80)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    tuned_results = {}

    grids = {
        "Tuned Ridge": {
            "estimator": Ridge(random_state=42),
            "param_grid": {
                "alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
            }
        },
        "Tuned Lasso": {
            "estimator": Lasso(random_state=42, max_iter=2000),
            "param_grid": {
                "alpha": [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
            }
        },
        "Tuned ElasticNet": {
            "estimator": ElasticNet(random_state=42, max_iter=2000),
            "param_grid": {
                "alpha": [0.01, 0.05, 0.1, 0.5],
                "l1_ratio": [0.2, 0.5, 0.8]
            }
        },
        "Tuned Random Forest": {
            "estimator": RandomForestRegressor(random_state=42, n_jobs=-1),
            "param_grid": {
                "n_estimators": [100, 150, 200],
                "max_depth": [8, 12, 16, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4]
            }
        },
        "Tuned Gradient Boosting": {
            "estimator": GradientBoostingRegressor(random_state=42),
            "param_grid": {
                "n_estimators": [80, 120, 160],
                "learning_rate": [0.03, 0.05, 0.08, 0.1],
                "max_depth": [2, 3, 4],
                "subsample": [0.7, 0.85, 1.0]
            }
        },
        "Tuned Hist Gradient Boosting": {
            "estimator": HistGradientBoostingRegressor(random_state=42),
            "param_grid": {
                "max_iter": [80, 120, 160],
                "learning_rate": [0.03, 0.05, 0.08, 0.1],
                "max_leaf_nodes": [15, 25, 31],
                "min_samples_leaf": [10, 20]
            }
        }
    }

    print(f"{'Model':<28} | {'Best CV R²':<10} | {'Val MAE':<8} | {'Val RMSE':<9} | {'Val R²':<7} | {'Val MAPE':<9}")
    print("-" * 80)

    for name, config in grids.items():
        grid_search = GridSearchCV(
            estimator=config["estimator"],
            param_grid=config["param_grid"],
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
            refit=True
        )
        grid_search.fit(X_train, y_train)

        best_estimator = grid_search.best_estimator_
        train_preds = best_estimator.predict(X_train)
        val_preds = best_estimator.predict(X_val)
        test_preds = best_estimator.predict(X_test)

        train_metrics = calculate_metrics(y_train, train_preds)
        val_metrics = calculate_metrics(y_val, val_preds)
        test_metrics = calculate_metrics(y_test, test_preds)

        tuned_results[name] = {
            "model_obj": best_estimator,
            "best_params": grid_search.best_params_,
            "best_cv_score_mae": -float(grid_search.best_score_),
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics
        }

        print(f"{name:<28} | {val_metrics['r2']:<10.4f} | {val_metrics['mae']:<8.3f} | {val_metrics['rmse']:<9.3f} | {val_metrics['r2']:<7.4f} | {val_metrics['mape']:<8.2f}%")
        print(f"   --> Best Params: {grid_search.best_params_}")

    print("=" * 80)
    return tuned_results


def plot_model_comparison(baseline_results, tuned_results, output_path):
    """
    Generates a benchmark comparison bar chart across all baseline & tuned models.
    """
    records = []
    for name, data in baseline_results.items():
        records.append({
            "Model": name,
            "Category": "Baseline",
            "Val_MAE": data["val"]["mae"],
            "Val_RMSE": data["val"]["rmse"],
            "Val_R2": data["val"]["r2"],
            "Val_MAPE": data["val"]["mape"],
            "Test_MAE": data["test"]["mae"],
            "Test_R2": data["test"]["r2"]
        })

    for name, data in tuned_results.items():
        records.append({
            "Model": name.replace("Tuned ", ""),
            "Category": "Tuned",
            "Val_MAE": data["val"]["mae"],
            "Val_RMSE": data["val"]["rmse"],
            "Val_R2": data["val"]["r2"],
            "Val_MAPE": data["val"]["mape"],
            "Test_MAE": data["test"]["mae"],
            "Test_R2": data["test"]["r2"]
        })

    df_comp = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor("#FFFFFF")

    palette = {"Baseline": "#5DADE2", "Tuned": "#2E86C1"}

    # 1. Validation MAE (Lower is better)
    sns.barplot(data=df_comp, x="Model", y="Val_MAE", hue="Category", ax=axes[0], palette=palette)
    axes[0].set_title("Validation MAE (Lower is Better)", fontsize=13, fontweight="bold", pad=10)
    axes[0].set_ylabel("Mean Absolute Error (min)", fontsize=11)
    axes[0].tick_params(axis="x", rotation=40)
    axes[0].grid(axis="y", linestyle="--", alpha=0.6)
    for p in axes[0].patches:
        h = p.get_height()
        if h > 0:
            axes[0].annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2., h / 2),
                             ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    # 2. Validation RMSE (Lower is better)
    sns.barplot(data=df_comp, x="Model", y="Val_RMSE", hue="Category", ax=axes[1], palette=palette)
    axes[1].set_title("Validation RMSE (Lower is Better)", fontsize=13, fontweight="bold", pad=10)
    axes[1].set_ylabel("Root Mean Squared Error (min)", fontsize=11)
    axes[1].tick_params(axis="x", rotation=40)
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)
    for p in axes[1].patches:
        h = p.get_height()
        if h > 0:
            axes[1].annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2., h / 2),
                             ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    # 3. Validation R² (Higher is better)
    sns.barplot(data=df_comp, x="Model", y="Val_R2", hue="Category", ax=axes[2], palette=palette)
    axes[2].set_title("Validation R² Score (Higher is Better)", fontsize=13, fontweight="bold", pad=10)
    axes[2].set_ylabel("R² Score", fontsize=11)
    axes[2].set_ylim(0.5, 1.0)
    axes[2].tick_params(axis="x", rotation=40)
    axes[2].grid(axis="y", linestyle="--", alpha=0.6)
    for p in axes[2].patches:
        h = p.get_height()
        if h > 0:
            axes[2].annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., 0.5 + (h - 0.5) / 2),
                             ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    plt.suptitle("Model Benchmark & Tuning Comparison", fontsize=16, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Model Comparison chart to: {output_path}")


def plot_actual_vs_predicted(y_val, y_val_pred, y_test, y_test_pred, metrics_val, metrics_test, output_path):
    """
    Plots Actual vs. Predicted values for Validation and Test sets with identity reference line.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor("#FFFFFF")

    # Validation Set
    min_val = min(y_val.min(), y_val_pred.min()) - 5
    max_val = max(y_val.max(), y_val_pred.max()) + 5
    axes[0].scatter(y_val, y_val_pred, color="#2E86C1", alpha=0.7, edgecolors="k", s=50, label="Predictions")
    axes[0].plot([min_val, max_val], [min_val, max_val], color="#E74C3C", linestyle="--", linewidth=2, label="Identity (y = x)")
    axes[0].set_title("Validation Set: Actual vs. Predicted", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Actual Delivery Time (min)", fontsize=11)
    axes[0].set_ylabel("Predicted Delivery Time (min)", fontsize=11)
    axes[0].set_xlim(min_val, max_val)
    axes[0].set_ylim(min_val, max_val)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left")

    val_text = f"MAE: {metrics_val['mae']:.2f} min\nRMSE: {metrics_val['rmse']:.2f} min\nR²: {metrics_val['r2']:.4f}\nMAPE: {metrics_val['mape']:.1f}%"
    axes[0].text(0.95, 0.08, val_text, transform=axes[0].transAxes, verticalalignment="bottom",
                 horizontalalignment="right", bbox=dict(boxstyle="round,pad=0.5", facecolor="#EBF5FB", edgecolor="#2E86C1", alpha=0.9),
                 fontsize=10, fontweight="bold")

    # Test Set
    min_test = min(y_test.min(), y_test_pred.min()) - 5
    max_test = max(y_test.max(), y_test_pred.max()) + 5
    axes[1].scatter(y_test, y_test_pred, color="#27AE60", alpha=0.7, edgecolors="k", s=50, label="Predictions")
    axes[1].plot([min_test, max_test], [min_test, max_test], color="#E74C3C", linestyle="--", linewidth=2, label="Identity (y = x)")
    axes[1].set_title("Test Set: Actual vs. Predicted", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Actual Delivery Time (min)", fontsize=11)
    axes[1].set_ylabel("Predicted Delivery Time (min)", fontsize=11)
    axes[1].set_xlim(min_test, max_test)
    axes[1].set_ylim(min_test, max_test)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper left")

    test_text = f"MAE: {metrics_test['mae']:.2f} min\nRMSE: {metrics_test['rmse']:.2f} min\nR²: {metrics_test['r2']:.4f}\nMAPE: {metrics_test['mape']:.1f}%"
    axes[1].text(0.95, 0.08, test_text, transform=axes[1].transAxes, verticalalignment="bottom",
                 horizontalalignment="right", bbox=dict(boxstyle="round,pad=0.5", facecolor="#EAFAF1", edgecolor="#27AE60", alpha=0.9),
                 fontsize=10, fontweight="bold")

    plt.suptitle("Best Delivery Time Model: Actual vs. Predicted Evaluation", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Actual vs Predicted plot to: {output_path}")


def plot_residual_distribution(y_test, y_test_pred, output_path):
    """
    Plots residual distribution (histogram + KDE) and Residuals vs Predicted scatter plot.
    """
    residuals = y_test - y_test_pred
    mean_res = float(np.mean(residuals))
    std_res = float(np.std(residuals))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor("#FFFFFF")

    # 1. Residual Histogram + KDE
    sns.histplot(residuals, kde=True, ax=axes[0], color="#8E44AD", bins=20, edgecolor="black", alpha=0.6)
    axes[0].axvline(0, color="#E74C3C", linestyle="--", linewidth=2, label="Zero Error Line")
    axes[0].axvline(mean_res, color="#F39C12", linestyle=":", linewidth=2, label=f"Mean Residual ({mean_res:+.2f})")
    axes[0].set_title("Test Residual Distribution (Error = Actual - Pred)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Residual (minutes)", fontsize=11)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right")

    res_stats = f"Mean: {mean_res:+.2f} min\nStd Dev: {std_res:.2f} min\nMedian: {np.median(residuals):+.2f} min"
    axes[0].text(0.05, 0.80, res_stats, transform=axes[0].transAxes, verticalalignment="top",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#F4ECF7", edgecolor="#8E44AD", alpha=0.9),
                 fontsize=10, fontweight="bold")

    # 2. Residuals vs Predicted (Homoscedasticity check)
    axes[1].scatter(y_test_pred, residuals, color="#2980B9", alpha=0.7, edgecolors="k", s=50)
    axes[1].axhline(0, color="#E74C3C", linestyle="--", linewidth=2, label="Zero Error Line")
    axes[1].axhline(mean_res + 2 * std_res, color="#95A5A6", linestyle=":", linewidth=1.5, label="+2σ Upper Bound")
    axes[1].axhline(mean_res - 2 * std_res, color="#95A5A6", linestyle=":", linewidth=1.5, label="-2σ Lower Bound")
    axes[1].set_title("Residuals vs. Predicted Delivery Time", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Predicted Delivery Time (min)", fontsize=11)
    axes[1].set_ylabel("Residual (minutes)", fontsize=11)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right")

    plt.suptitle("Residual Diagnostics & Error Analysis", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Residual Distribution plot to: {output_path}")


def plot_feature_importance(best_model, feature_names, rf_model, output_path):
    """
    Plots Feature Importances / Standardized Coefficients.
    Left: Ridge standardized regression coefficients (magnitude and direction).
    Right: Random Forest relative feature importances.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor("#FFFFFF")

    # 1. Best Model Coefficients (if linear/ridge/lasso)
    if hasattr(best_model, "coef_"):
        coefs = best_model.coef_
        df_coef = pd.DataFrame({"Feature": feature_names, "Coefficient": coefs})
        df_coef["Abs_Coefficient"] = df_coef["Coefficient"].abs()
        df_coef = df_coef.sort_values(by="Abs_Coefficient", ascending=True)

        colors = ["#27AE60" if c >= 0 else "#E74C3C" for c in df_coef["Coefficient"]]
        bars = axes[0].barh(df_coef["Feature"], df_coef["Coefficient"], color=colors, edgecolor="black", alpha=0.85)
        axes[0].axvline(0, color="black", linestyle="-", linewidth=1)
        axes[0].set_title(f"Best Model ({best_model.__class__.__name__}) Standardized Coefficients", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Standardized Coefficient Impact (min)", fontsize=11)
        axes[0].grid(axis="x", linestyle="--", alpha=0.6)

        for bar in bars:
            val = bar.get_width()
            offset = 0.3 if val >= 0 else -0.3
            ha = "left" if val >= 0 else "right"
            axes[0].text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.2f}",
                         va="center", ha=ha, fontsize=9, fontweight="bold")
    else:
        axes[0].text(0.5, 0.5, "Best model is tree-based (see right panel)", ha="center", va="center")

    # 2. Random Forest / Tree Feature Importance
    if hasattr(rf_model, "feature_importances_"):
        rf_imp = rf_model.feature_importances_
        df_rf = pd.DataFrame({"Feature": feature_names, "Importance": rf_imp})
        df_rf = df_rf.sort_values(by="Importance", ascending=True)

        bars2 = axes[1].barh(df_rf["Feature"], df_rf["Importance"], color="#2980B9", edgecolor="black", alpha=0.85)
        axes[1].set_title("Random Forest Relative Feature Importance (Gini/Variance)", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Relative Importance Score", fontsize=11)
        axes[1].grid(axis="x", linestyle="--", alpha=0.6)

        for bar in bars2:
            val = bar.get_width()
            axes[1].text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                         va="center", ha="left", fontsize=9, fontweight="bold")

    plt.suptitle("Model Feature Attribution & Importance Comparison", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Feature Importance plot to: {output_path}")


def train_and_export_pipeline():
    """
    Main orchestration routine:
    1. Loads preprocessed and raw datasets.
    2. Benchmarks baseline models.
    3. Tunes candidate models.
    4. Identifies the best model.
    5. Builds and fits the end-to-end Pipeline on raw training data.
    6. Validates pipeline predictions on test set.
    7. Generates evaluation charts.
    8. Serializes best pipeline model and metric summaries.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    # 1. Load Preprocessed and Raw Data
    print("Loading data splits...")
    X_train_p, X_val_p, X_test_p, y_train, y_val, y_test = load_data(preprocessed=True)
    X_train_raw, X_val_raw, X_test_raw, _, _, _ = load_data(preprocessed=False)
    feature_names = list(X_train_p.columns)
    print(f"Loaded {len(X_train_p)} train, {len(X_val_p)} val, {len(X_test_p)} test samples with {len(feature_names)} preprocessed features.")

    # 2. Benchmark Baseline Models
    baseline_models = get_baseline_models()
    baseline_results = benchmark_baseline_models(baseline_models, X_train_p, y_train, X_val_p, y_val, X_test_p, y_test)

    # 3. Hyperparameter Tuning
    tuned_results = run_hyperparameter_tuning(X_train_p, y_train, X_val_p, y_val, X_test_p, y_test)

    # 4. Model Selection
    # Combine baseline and tuned models, find the model with lowest validation MAE & highest R²
    all_candidates = {}
    for name, res in baseline_results.items():
        all_candidates[f"Baseline {name}"] = res
    for name, res in tuned_results.items():
        all_candidates[name] = res

    # Sort candidates by validation MAE ascending, then validation R2 descending
    sorted_candidates = sorted(
        all_candidates.items(),
        key=lambda item: (item[1]["val"]["mae"], -item[1]["val"]["r2"])
    )

    best_candidate_name, best_candidate_info = sorted_candidates[0]
    best_estimator = best_candidate_info["model_obj"]

    print("\n" + "=" * 80)
    print(f"SELECTED BEST MODEL: {best_candidate_name}")
    print("=" * 80)
    print(f"Validation Metrics -> MAE: {best_candidate_info['val']['mae']:.3f} min | RMSE: {best_candidate_info['val']['rmse']:.3f} min | R²: {best_candidate_info['val']['r2']:.4f} | MAPE: {best_candidate_info['val']['mape']:.2f}%")
    print(f"Test Metrics       -> MAE: {best_candidate_info['test']['mae']:.3f} min | RMSE: {best_candidate_info['test']['rmse']:.3f} min | R²: {best_candidate_info['test']['r2']:.4f} | MAPE: {best_candidate_info['test']['mape']:.2f}%")
    if "best_params" in best_candidate_info:
        print(f"Optimal Hyperparameters: {best_candidate_info['best_params']}")
    print("=" * 80)

    # 5. Build and Fit Full End-to-End Pipeline
    print("\nBuilding end-to-end inference Pipeline (preprocessor + best model)...")
    preprocessor = create_preprocessor()
    
    # Train pipeline on X_train_raw, y_train
    fresh_best_estimator = clone(best_estimator)
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", fresh_best_estimator)
    ])
    pipeline.fit(X_train_raw, y_train)

    # Validate pipeline predictions against direct preprocessed model predictions
    pipeline_val_preds = pipeline.predict(X_val_raw)
    pipeline_test_preds = pipeline.predict(X_test_raw)

    direct_val_preds = best_estimator.predict(X_val_p)
    direct_test_preds = best_estimator.predict(X_test_p)

    np.testing.assert_allclose(pipeline_val_preds, direct_val_preds, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pipeline_test_preds, direct_test_preds, rtol=1e-5, atol=1e-5)
    print("End-to-end Pipeline predictions validated: 100% equivalent to preprocessed transformer predictions!")

    # 6. Generate Visualizations
    print("\nGenerating evaluation charts...")
    plot_model_comparison(
        baseline_results=baseline_results,
        tuned_results=tuned_results,
        output_path=os.path.join(EVAL_DIR, "model_comparison.png")
    )

    plot_actual_vs_predicted(
        y_val=y_val,
        y_val_pred=pipeline_val_preds,
        y_test=y_test,
        y_test_pred=pipeline_test_preds,
        metrics_val=best_candidate_info["val"],
        metrics_test=best_candidate_info["test"],
        output_path=os.path.join(EVAL_DIR, "actual_vs_predicted.png")
    )

    plot_residual_distribution(
        y_test=y_test,
        y_test_pred=pipeline_test_preds,
        output_path=os.path.join(EVAL_DIR, "residual_distribution.png")
    )

    # For feature attribution, get RF model for tree comparison
    rf_obj = tuned_results.get("Tuned Random Forest", {}).get("model_obj", baseline_results.get("Random Forest", {}).get("model_obj"))
    plot_feature_importance(
        best_model=best_estimator,
        feature_names=feature_names,
        rf_model=rf_obj,
        output_path=os.path.join(EVAL_DIR, "feature_importance.png")
    )

    # 7. Export Model Artifact & Metrics
    model_artifact_path = os.path.join(MODELS_DIR, "best_delivery_model.joblib")
    joblib.dump(pipeline, model_artifact_path)
    print(f"\nExported serialized pipeline to: {model_artifact_path}")

    # Build comprehensive comparison JSON
    comparison_summary = {}
    for name, res in all_candidates.items():
        comparison_summary[name] = {
            "val_mae": res["val"]["mae"],
            "val_rmse": res["val"]["rmse"],
            "val_r2": res["val"]["r2"],
            "val_mape": res["val"]["mape"],
            "test_mae": res["test"]["mae"],
            "test_rmse": res["test"]["rmse"],
            "test_r2": res["test"]["r2"],
            "test_mape": res["test"]["mape"],
            "best_params": res.get("best_params", "default")
        }

    comparison_json_path = os.path.join(MODELS_DIR, "model_comparison.json")
    with open(comparison_json_path, "w") as f:
        json.dump(comparison_summary, f, indent=2)
    print(f"Exported model comparison benchmark to: {comparison_json_path}")

    # Build evaluation metrics JSON
    evaluation_metrics = {
        "model_name": best_candidate_name,
        "model_class": best_estimator.__class__.__name__,
        "model_path": model_artifact_path,
        "optimal_hyperparameters": best_candidate_info.get("best_params", "default"),
        "train_metrics": best_candidate_info["train"],
        "validation_metrics": best_candidate_info["val"],
        "test_metrics": best_candidate_info["test"],
        "target_variable": TARGET_COL,
        "input_features": {
            "numeric_features": NUMERIC_FEATURES,
            "ordinal_features": ORDINAL_FEATURES,
            "nominal_features": NOMINAL_CATEGORIES
        },
        "encoded_feature_names": feature_names,
        "visualizations": {
            "model_comparison": os.path.join(EVAL_DIR, "model_comparison.png"),
            "actual_vs_predicted": os.path.join(EVAL_DIR, "actual_vs_predicted.png"),
            "residual_distribution": os.path.join(EVAL_DIR, "residual_distribution.png"),
            "feature_importance": os.path.join(EVAL_DIR, "feature_importance.png")
        }
    }

    # Save to both best_delivery_model_metrics.json and evaluation_metrics.json
    for filename in ["best_delivery_model_metrics.json", "evaluation_metrics.json"]:
        metrics_path = os.path.join(MODELS_DIR, filename)
        with open(metrics_path, "w") as f:
            json.dump(evaluation_metrics, f, indent=2)
        print(f"Exported evaluation metrics to: {metrics_path}")

    print("\nModel training, tuning, evaluation, and pipeline export completed successfully!")
    return evaluation_metrics


if __name__ == "__main__":
    train_and_export_pipeline()
