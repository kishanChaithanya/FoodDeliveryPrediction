#!/usr/bin/env python3
"""
Exploratory Data Analysis (EDA) for Food Delivery Time Prediction.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 300

CSV_PATH = "/Users/kishan/projects/FoodDeliveryPrediction/Food_Delivery_Times.csv"
OUTPUT_DIR = "/Users/kishan/projects/FoodDeliveryPrediction/visualizations/eda"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_eda():
    df = pd.read_csv(CSV_PATH)
    print("Dataset shape:", df.shape)
    print("\nColumns and Data Types:")
    print(df.dtypes)
    
    print("\nMissing Values:")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    
    # Statistical Summary
    desc = df.describe().to_dict()
    
    # Missing info
    missing_info = {
        col: {
            "missing_count": int(df[col].isnull().sum()),
            "missing_pct": float(df[col].isnull().mean() * 100)
        }
        for col in df.columns
    }
    
    # Value counts for categoricals
    categorical_cols = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
    cat_counts = {col: df[col].value_counts(dropna=False).to_dict() for col in categorical_cols}
    # Convert any nan keys to string
    cat_counts = {col: {str(k): int(v) for k, v in counts.items()} for col, counts in cat_counts.items()}
    
    # Outliers analysis using IQR on Delivery_Time_min
    q1 = df["Delivery_Time_min"].quantile(0.25)
    q3 = df["Delivery_Time_min"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = df[(df["Delivery_Time_min"] < lower_bound) | (df["Delivery_Time_min"] > upper_bound)]
    print(f"\nDelivery Time IQR: {iqr:.2f}, Lower Bound: {lower_bound:.2f}, Upper Bound: {upper_bound:.2f}")
    print(f"Number of Delivery Time Outliers: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")
    
    # Numeric correlations
    num_df = df.select_dtypes(include=[np.number]).drop(columns=["Order_ID"], errors="ignore")
    corr_matrix = num_df.corr().to_dict()
    
    summary = {
        "total_records": len(df),
        "total_features": len(df.columns),
        "numerical_features": list(num_df.columns),
        "categorical_features": categorical_cols,
        "missing_summary": missing_info,
        "categorical_distributions": cat_counts,
        "descriptive_statistics": desc,
        "iqr_outliers": {
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "outlier_count": len(outliers)
        },
        "correlations_with_target": {k: float(v) for k, v in num_df.corr()["Delivery_Time_min"].items()}
    }
    
    with open(os.path.join(OUTPUT_DIR, "eda_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved summary to eda_summary.json")

    # 1. Delivery Time Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df["Delivery_Time_min"], kde=True, ax=axes[0], color="#2b5c8f", bins=30)
    axes[0].axvline(df["Delivery_Time_min"].mean(), color="crimson", linestyle="--", label=f"Mean: {df['Delivery_Time_min'].mean():.1f} min")
    axes[0].axvline(df["Delivery_Time_min"].median(), color="forestgreen", linestyle="-", label=f"Median: {df['Delivery_Time_min'].median():.1f} min")
    axes[0].set_title("Delivery Time (min) Distribution & KDE", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Delivery Time (minutes)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    sns.boxplot(y=df["Delivery_Time_min"], ax=axes[1], color="#79addc", width=0.4)
    axes[1].set_title("Delivery Time Boxplot (Outlier Detection)", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Delivery Time (minutes)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "delivery_time_distribution.png"))
    plt.close()

    # 2. Delivery Time vs Distance
    plt.figure(figsize=(9, 6))
    traffic_order = ["Low", "Medium", "High"]
    sns.scatterplot(
        data=df, 
        x="Distance_km", 
        y="Delivery_Time_min", 
        hue="Traffic_Level", 
        hue_order=traffic_order,
        palette={"Low": "#2ca02c", "Medium": "#ff7f0e", "High": "#d62728"},
        alpha=0.7, 
        s=60
    )
    sns.regplot(
        data=df, 
        x="Distance_km", 
        y="Delivery_Time_min", 
        scatter=False, 
        color="navy", 
        line_kws={"linestyle": "--", "linewidth": 2, "label": "Overall Trendline"}
    )
    plt.title("Delivery Time vs Distance (km) Colored by Traffic Level", fontsize=14, fontweight="bold")
    plt.xlabel("Distance (km)", fontsize=12)
    plt.ylabel("Delivery Time (minutes)", fontsize=12)
    plt.legend(title="Traffic Level")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "delivery_time_vs_distance.png"))
    plt.close()

    # 3. Traffic Level Impact
    plt.figure(figsize=(8, 6))
    df_clean_traffic = df.dropna(subset=["Traffic_Level"])
    sns.boxplot(
        data=df_clean_traffic, 
        x="Traffic_Level", 
        y="Delivery_Time_min", 
        order=["Low", "Medium", "High"],
        palette=["#66c2a5", "#fc8d62", "#8da0cb"],
        width=0.5
    )
    sns.stripplot(
        data=df_clean_traffic, 
        x="Traffic_Level", 
        y="Delivery_Time_min", 
        order=["Low", "Medium", "High"],
        color="black", 
        alpha=0.25, 
        jitter=0.2, 
        size=4
    )
    plt.title("Impact of Traffic Level on Delivery Time", fontsize=14, fontweight="bold")
    plt.xlabel("Traffic Level", fontsize=12)
    plt.ylabel("Delivery Time (minutes)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "traffic_level_impact.png"))
    plt.close()

    # 4. Weather Condition Impact
    plt.figure(figsize=(10, 6))
    df_clean_weather = df.dropna(subset=["Weather"])
    weather_order = df_clean_weather.groupby("Weather")["Delivery_Time_min"].median().sort_values().index
    sns.boxplot(
        data=df_clean_weather, 
        x="Weather", 
        y="Delivery_Time_min", 
        order=weather_order,
        palette="Blues_r",
        width=0.55
    )
    sns.stripplot(
        data=df_clean_weather, 
        x="Weather", 
        y="Delivery_Time_min", 
        order=weather_order,
        color="darkblue", 
        alpha=0.2, 
        jitter=0.2, 
        size=4
    )
    plt.title("Impact of Weather Conditions on Delivery Time", fontsize=14, fontweight="bold")
    plt.xlabel("Weather Condition", fontsize=12)
    plt.ylabel("Delivery Time (minutes)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "weather_condition_impact.png"))
    plt.close()

    # 5. Preparation Time Relationship
    plt.figure(figsize=(8, 6))
    sns.regplot(
        data=df, 
        x="Preparation_Time_min", 
        y="Delivery_Time_min", 
        color="#8e44ad",
        scatter_kws={"alpha": 0.5, "s": 40},
        line_kws={"color": "#2c3e50", "linewidth": 2}
    )
    plt.title("Delivery Time vs Restaurant Preparation Time", fontsize=14, fontweight="bold")
    plt.xlabel("Preparation Time (minutes)", fontsize=12)
    plt.ylabel("Delivery Time (minutes)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "prep_time_relationship.png"))
    plt.close()

    # 6. Correlation Heatmap
    # Create encoded df for full correlation
    encoded_df = df.copy().drop(columns=["Order_ID"], errors="ignore")
    traffic_map = {"Low": 0, "Medium": 1, "High": 2}
    encoded_df["Traffic_Level_Num"] = encoded_df["Traffic_Level"].map(traffic_map)
    # One-hot encode categoricals for correlation analysis
    encoded_df = pd.get_dummies(encoded_df, columns=["Weather", "Time_of_Day", "Vehicle_Type"], drop_first=True)
    
    plt.figure(figsize=(12, 10))
    corr = encoded_df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, 
        mask=mask, 
        annot=True, 
        fmt=".2f", 
        cmap="coolwarm", 
        vmin=-1, 
        vmax=1, 
        cbar_kws={"shrink": 0.8},
        linewidths=0.5
    )
    plt.title("Feature Correlation Matrix (Numerical & Encoded Features)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_matrix.png"))
    plt.close()

    # 7. Vehicle Type and Time of Day
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=df, x="Vehicle_Type", y="Delivery_Time_min", ax=axes[0], palette="Set2")
    axes[0].set_title("Delivery Time by Vehicle Type", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Vehicle Type")
    axes[0].set_ylabel("Delivery Time (minutes)")

    df_clean_tod = df.dropna(subset=["Time_of_Day"])
    tod_order = ["Morning", "Afternoon", "Evening", "Night"]
    sns.boxplot(data=df_clean_tod, x="Time_of_Day", y="Delivery_Time_min", order=tod_order, ax=axes[1], palette="Pastel1")
    axes[1].set_title("Delivery Time by Time of Day", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Time of Day")
    axes[1].set_ylabel("Delivery Time (minutes)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "vehicle_and_time_impact.png"))
    plt.close()

    print("All EDA visualizations successfully generated in:", OUTPUT_DIR)

if __name__ == "__main__":
    run_eda()
