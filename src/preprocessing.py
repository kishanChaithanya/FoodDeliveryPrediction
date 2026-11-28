#!/usr/bin/env python3
"""
Data Preprocessing Pipeline for Food Delivery Time Prediction.
Handles:
- Missing value imputation (numerical: median, categorical: most_frequent)
- Robust string cleaning (handling empty strings, None, 'nan')
- Ordinal encoding for Traffic_Level [Low: 0, Medium: 1, High: 2]
- One-hot encoding for nominal categoricals (Weather, Time_of_Day, Vehicle_Type)
- Feature scaling for numerical attributes (Distance_km, Preparation_Time_min, Courier_Experience_yrs)
- Leakage-free train / validation / test splits
- Model / Transformer persistence via joblib
- Helper utilities for model training and app inference
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

CSV_PATH = "/Users/kishan/projects/FoodDeliveryPrediction/Food_Delivery_Times.csv"
DATA_DIR = "/Users/kishan/projects/FoodDeliveryPrediction/data"
MODELS_DIR = "/Users/kishan/projects/FoodDeliveryPrediction/models"

NUMERIC_FEATURES = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
ORDINAL_FEATURES = ["Traffic_Level"]
ORDINAL_CATEGORIES = [["Low", "Medium", "High"]]
NOMINAL_CATEGORIES = ["Weather", "Time_of_Day", "Vehicle_Type"]
TARGET_COL = "Delivery_Time_min"
DROP_COLS = ["Order_ID"]


def _clean_missing_strings(df):
    """Replaces empty strings, 'None', 'nan', None with np.nan for robust imputation."""
    if isinstance(df, pd.DataFrame):
        return df.replace({None: np.nan, "": np.nan, "None": np.nan, "nan": np.nan, "NaN": np.nan})
    return df


def create_preprocessor():
    """Builds a scikit-learn ColumnTransformer for preprocessing."""
    numeric_transformer = Pipeline(
        steps=[
            ("cleaner", FunctionTransformer(_clean_missing_strings, validate=False, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    traffic_transformer = Pipeline(
        steps=[
            ("cleaner", FunctionTransformer(_clean_missing_strings, validate=False, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    nominal_transformer = Pipeline(
        steps=[
            ("cleaner", FunctionTransformer(_clean_missing_strings, validate=False, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("ord", traffic_transformer, ORDINAL_FEATURES),
            ("nom", nominal_transformer, NOMINAL_CATEGORIES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def create_full_pipeline(regressor):
    """Combines preprocessor and a regressor into an end-to-end inference pipeline."""
    return Pipeline(steps=[("preprocessor", create_preprocessor()), ("regressor", regressor)])


def load_preprocessor(filepath=None):
    """Loads saved preprocessor transformer artifact."""
    if filepath is None:
        filepath = os.path.join(MODELS_DIR, "preprocessor.joblib")
    return joblib.load(filepath)


def load_data(data_dir=DATA_DIR, preprocessed=True):
    """
    Convenience loader for splits.
    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    prefix = "_preprocessed" if preprocessed else ""
    X_train = pd.read_csv(os.path.join(data_dir, f"X_train{prefix}.csv"))
    X_val = pd.read_csv(os.path.join(data_dir, f"X_val{prefix}.csv"))
    X_test = pd.read_csv(os.path.join(data_dir, f"X_test{prefix}.csv"))
    y_train = pd.read_csv(os.path.join(data_dir, "y_train.csv"))[TARGET_COL]
    y_val = pd.read_csv(os.path.join(data_dir, "y_val.csv"))[TARGET_COL]
    y_test = pd.read_csv(os.path.join(data_dir, "y_test.csv"))[TARGET_COL]
    return X_train, X_val, X_test, y_train, y_val, y_test


def run_pipeline(random_state=42, test_size=0.1, val_size=0.1):
    """
    Splits the data into train (80%), validation (10%), and test (10%),
    fits the preprocessor ONLY on the train set (to prevent data leakage),
    transforms all splits, and saves artifacts.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} records from {CSV_PATH}")

    # Drop Order_ID
    df_clean = df.drop(columns=DROP_COLS, errors="ignore")

    X = df_clean.drop(columns=[TARGET_COL])
    y = df_clean[TARGET_COL]

    # Split: First split out test set (10%)
    # Then split out validation set (10% of total -> 0.1 / 0.9 = ~0.1111 of remaining)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    val_relative_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_relative_size, random_state=random_state
    )

    print(f"Train split size: {len(X_train)} ({len(X_train)/len(df):.1%})")
    print(f"Validation split size: {len(X_val)} ({len(X_val)/len(df):.1%})")
    print(f"Test split size: {len(X_test)} ({len(X_test)/len(df):.1%})")

    # Fit preprocessor strictly on X_train
    preprocessor = create_preprocessor()
    preprocessor.fit(X_train)

    # Transform splits
    X_train_trans = preprocessor.transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)

    # Get feature names
    feature_names = list(preprocessor.get_feature_names_out())
    print(f"Preprocessed Feature Names ({len(feature_names)}): {feature_names}")

    # Build DataFrame representations of preprocessed features
    df_X_train_trans = pd.DataFrame(X_train_trans, columns=feature_names, index=X_train.index)
    df_X_val_trans = pd.DataFrame(X_val_trans, columns=feature_names, index=X_val.index)
    df_X_test_trans = pd.DataFrame(X_test_trans, columns=feature_names, index=X_test.index)

    # Save raw splits
    X_train.to_csv(os.path.join(DATA_DIR, "X_train.csv"), index=False)
    X_val.to_csv(os.path.join(DATA_DIR, "X_val.csv"), index=False)
    X_test.to_csv(os.path.join(DATA_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(DATA_DIR, "y_train.csv"), index=False)
    y_val.to_csv(os.path.join(DATA_DIR, "y_val.csv"), index=False)
    y_test.to_csv(os.path.join(DATA_DIR, "y_test.csv"), index=False)

    # Combined raw splits with target
    train_raw = pd.concat([X_train, y_train], axis=1)
    val_raw = pd.concat([X_val, y_val], axis=1)
    test_raw = pd.concat([X_test, y_test], axis=1)
    train_raw.to_csv(os.path.join(DATA_DIR, "train_raw.csv"), index=False)
    val_raw.to_csv(os.path.join(DATA_DIR, "val_raw.csv"), index=False)
    test_raw.to_csv(os.path.join(DATA_DIR, "test_raw.csv"), index=False)

    # Save preprocessed feature matrices
    df_X_train_trans.to_csv(os.path.join(DATA_DIR, "X_train_preprocessed.csv"), index=False)
    df_X_val_trans.to_csv(os.path.join(DATA_DIR, "X_val_preprocessed.csv"), index=False)
    df_X_test_trans.to_csv(os.path.join(DATA_DIR, "X_test_preprocessed.csv"), index=False)

    # Combined preprocessed splits with target
    train_preprocessed = df_X_train_trans.copy()
    train_preprocessed[TARGET_COL] = y_train.values
    val_preprocessed = df_X_val_trans.copy()
    val_preprocessed[TARGET_COL] = y_val.values
    test_preprocessed = df_X_test_trans.copy()
    test_preprocessed[TARGET_COL] = y_test.values

    train_preprocessed.to_csv(os.path.join(DATA_DIR, "train_preprocessed.csv"), index=False)
    val_preprocessed.to_csv(os.path.join(DATA_DIR, "val_preprocessed.csv"), index=False)
    test_preprocessed.to_csv(os.path.join(DATA_DIR, "test_preprocessed.csv"), index=False)

    # Save preprocessor artifact
    preprocessor_path = os.path.join(MODELS_DIR, "preprocessor.joblib")
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Saved fitted preprocessor to: {preprocessor_path}")

    # Split metadata
    metadata = {
        "random_state": random_state,
        "total_records": len(df),
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
        "feature_names_in": list(X.columns),
        "feature_names_out": feature_names,
        "numeric_features": NUMERIC_FEATURES,
        "ordinal_features": ORDINAL_FEATURES,
        "nominal_features": NOMINAL_CATEGORIES,
        "target_col": TARGET_COL,
        "preprocessor_path": preprocessor_path,
        "summary_statistics": {
            "y_train_mean": float(y_train.mean()),
            "y_train_std": float(y_train.std()),
            "y_val_mean": float(y_val.mean()),
            "y_val_std": float(y_val.std()),
            "y_test_mean": float(y_test.mean()),
            "y_test_std": float(y_test.std()),
        },
    }
    with open(os.path.join(DATA_DIR, "split_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("Preprocessing completed successfully!")
    return metadata


if __name__ == "__main__":
    run_pipeline()
