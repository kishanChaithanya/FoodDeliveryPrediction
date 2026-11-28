#!/usr/bin/env python3
"""
FastBite | Food Delivery Time Prediction Web Application.
Interactive Streamlit application providing real-time delivery time predictions,
confidence intervals, factor impact breakdowns, batch predictions,
and comprehensive model evaluation & EDA dashboards.
"""

import json
import os
import sys

# Ensure matplotlib uses writable temporary directory
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from typing import Any, Dict, Optional

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from predict import (
    VALID_TIME_OF_DAY,
    VALID_TRAFFIC,
    VALID_VEHICLE,
    VALID_WEATHER,
    compute_factor_breakdown,
)
from src.model import (
    DEFAULT_COMPARISON_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    format_input,
    load_best_model,
    load_evaluation_metrics,
    load_model_comparison,
    predict_delivery_time,
)

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="FastBite | Food Delivery Time Predictor",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #FF4B4B;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555555;
        margin-bottom: 20px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        color: #ffffff;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #FF4B4B;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 15px;
    }
    .metric-title {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
    }
    .metric-value {
        font-size: 2.3rem;
        font-weight: 800;
        color: #38bdf8;
    }
    .metric-sub {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin-top: 5px;
    }
    .stat-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
    .preset-btn {
        margin-bottom: 5px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_cached_model():
    """Caches model loading to ensure instant response times."""
    return load_best_model()


@st.cache_data
def get_cached_metrics():
    """Caches evaluation metrics."""
    return load_evaluation_metrics()


@st.cache_data
def get_cached_comparison():
    """Caches model comparison dictionary."""
    return load_model_comparison()


# Load model safely
try:
    model = get_cached_model()
    metrics = get_cached_metrics()
except Exception as e:
    st.error(f"Error loading model pipeline: {e}")
    st.stop()


# ---------------------------------------------------------
# Sidebar Navigation & Model Info
# ---------------------------------------------------------
st.sidebar.markdown("# 🍔 FastBite AI")
st.sidebar.markdown("**Delivery Time Prediction Platform**")
st.sidebar.markdown("---")

nav_choice = st.sidebar.radio(
    "Navigation",
    [
        "🚀 Live Delivery Estimator",
        "📁 Batch Order Predictions",
        "📊 Model Evaluation & Benchmarks",
        "🔍 Exploratory Data Analysis (EDA)",
        "ℹ️ System Architecture & CLI",
    ],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🏆 Production Champion")
st.sidebar.info(
    f"""
    **Model:** {metrics.get('model_name', 'Tuned Lasso')}  
    **Validation MAE:** {metrics['validation_metrics']['mae']:.2f} min  
    **Validation R²:** {metrics['validation_metrics']['r2']:.4f}  
    **Test MAE:** {metrics['test_metrics']['mae']:.2f} min  
    **Test R²:** {metrics['test_metrics']['r2']:.4f}  
    **Features:** 13 encoded dimensions
    """
)

st.sidebar.markdown("---")
st.sidebar.caption("Google DeepMind Swarm • FoodDeliveryPrediction")


# =========================================================
# Page 1: 🚀 Live Delivery Estimator
# =========================================================
if nav_choice == "🚀 Live Delivery Estimator":
    st.markdown('<p class="main-header">🚀 Food Delivery Time Predictor</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Estimate exact delivery duration in minutes with 90% confidence intervals and feature factor breakdowns.</p>',
        unsafe_allow_html=True,
    )

    # Preset Quick-Load Buttons
    st.markdown("##### ⚡ Quick Scenarios")
    preset_cols = st.columns(4)

    if "preset" not in st.session_state:
        st.session_state["preset"] = {
            "distance": 6.5,
            "traffic": "Medium",
            "weather": "Clear",
            "prep_time": 15.0,
            "time_of_day": "Evening",
            "vehicle": "Scooter",
            "experience": 3.0,
        }

    if preset_cols[0].button("🥪 Standard Lunch", use_container_width=True):
        st.session_state["preset"] = {
            "distance": 4.5,
            "traffic": "Medium",
            "weather": "Clear",
            "prep_time": 12.0,
            "time_of_day": "Afternoon",
            "vehicle": "Scooter",
            "experience": 4.0,
        }
        st.rerun()

    if preset_cols[1].button("🌧️ Rainy Rush Hour", use_container_width=True):
        st.session_state["preset"] = {
            "distance": 8.5,
            "traffic": "High",
            "weather": "Rainy",
            "prep_time": 20.0,
            "time_of_day": "Evening",
            "vehicle": "Car",
            "experience": 2.0,
        }
        st.rerun()

    if preset_cols[2].button("❄️ Snowy Long Distance", use_container_width=True):
        st.session_state["preset"] = {
            "distance": 16.0,
            "traffic": "High",
            "weather": "Snowy",
            "prep_time": 25.0,
            "time_of_day": "Night",
            "vehicle": "Bike",
            "experience": 1.0,
        }
        st.rerun()

    if preset_cols[3].button("⚡ Quick Neighbor Snack", use_container_width=True):
        st.session_state["preset"] = {
            "distance": 1.5,
            "traffic": "Low",
            "weather": "Clear",
            "prep_time": 8.0,
            "time_of_day": "Morning",
            "vehicle": "Scooter",
            "experience": 5.0,
        }
        st.rerun()

    st.markdown("---")

    # Input Form Layout
    cur_p = st.session_state["preset"]

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("### 📍 Route & Environmental Conditions")

        distance_km = st.slider(
            "Delivery Distance (km)",
            min_value=0.5,
            max_value=25.0,
            value=float(cur_p["distance"]),
            step=0.1,
            help="Direct route transit distance between restaurant and customer.",
        )

        traffic_level = st.selectbox(
            "Traffic Congestion Level",
            options=VALID_TRAFFIC,
            index=VALID_TRAFFIC.index(cur_p["traffic"]),
            help="Real-time road congestion along the route.",
        )

        weather_condition = st.selectbox(
            "Weather Condition",
            options=VALID_WEATHER,
            index=VALID_WEATHER.index(cur_p["weather"]),
            help="Current meteorological conditions during transit.",
        )

        time_of_day = st.selectbox(
            "Time of Day",
            options=VALID_TIME_OF_DAY,
            index=VALID_TIME_OF_DAY.index(cur_p["time_of_day"]),
            help="Order dispatch time window.",
        )

    with col_right:
        st.markdown("### 👨‍🍳 Kitchen & Courier Logistics")

        prep_time_min = st.slider(
            "Restaurant Preparation Time (min)",
            min_value=5.0,
            max_value=45.0,
            value=float(cur_p["prep_time"]),
            step=1.0,
            help="Kitchen cook and packing duration before courier handoff.",
        )

        vehicle_type = st.selectbox(
            "Courier Vehicle Type",
            options=VALID_VEHICLE,
            index=VALID_VEHICLE.index(cur_p["vehicle"]),
            help="Type of vehicle used by the courier.",
        )

        courier_exp = st.slider(
            "Courier Experience (years)",
            min_value=0.0,
            max_value=10.0,
            value=float(cur_p["experience"]),
            step=0.5,
            help="Courier's delivery platform tenure.",
        )

        confidence_choice = st.select_slider(
            "Prediction Interval Confidence Level",
            options=[0.80, 0.90, 0.95],
            value=0.90,
            format_func=lambda x: f"{int(x * 100)}% Confidence",
            help="Statistical uncertainty band for estimated delivery time.",
        )

    # Prepare input payload
    input_payload = {
        "Distance_km": distance_km,
        "Traffic_Level": traffic_level,
        "Weather": weather_condition,
        "Preparation_Time_min": prep_time_min,
        "Time_of_Day": time_of_day,
        "Vehicle_Type": vehicle_type,
        "Courier_Experience_yrs": courier_exp,
    }

    # Execute Prediction
    pred_res = predict_delivery_time(input_payload, model=model, confidence_level=confidence_choice)
    breakdown = compute_factor_breakdown(input_payload, model=model)

    pred_min = pred_res["predicted_delivery_time_min"]
    ci = pred_res["confidence_interval"]
    lower_bound = ci["lower_bound_min"]
    upper_bound = ci["upper_bound_min"]

    st.markdown("---")
    st.markdown("### 🎯 Prediction Results")

    # Top KPI Metrics Cards
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

    hours = int(pred_min // 60)
    mins = int(round(pred_min % 60))
    time_display = f"{pred_min:.1f} min"
    if hours > 0:
        time_display += f" ({hours}h {mins}m)"

    with kpi_col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Estimated Delivery Time</div>
                <div class="metric-value">{pred_min:.1f} <span style="font-size: 1.1rem; color: #94a3b8;">min</span></div>
                <div class="metric-sub">{f"{hours} hr {mins} min" if hours > 0 else "Direct to Doorstep"}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi_col2:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left-color: #38bdf8;">
                <div class="metric-title">{ci['confidence_level']} Confidence Range</div>
                <div class="metric-value" style="font-size: 1.8rem;">{lower_bound:.1f} – {upper_bound:.1f}</div>
                <div class="metric-sub">Margin: ±{((upper_bound - lower_bound) / 2):.1f} min</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi_col3:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left-color: #f59e0b;">
                <div class="metric-title">Kitchen Prep Duration</div>
                <div class="metric-value" style="color: #f59e0b;">{prep_time_min:.0f} <span style="font-size: 1.1rem; color: #94a3b8;">min</span></div>
                <div class="metric-sub">{(prep_time_min / pred_min * 100):.0f}% of total delivery</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi_col4:
        est_transit = max(5.0, pred_min - prep_time_min)
        effective_speed = (distance_km / (est_transit / 60)) if est_transit > 0 else 0
        st.markdown(
            f"""
            <div class="metric-card" style="border-left-color: #10b981;">
                <div class="metric-title">Transit Road Time</div>
                <div class="metric-value" style="color: #10b981;">{est_transit:.1f} <span style="font-size: 1.1rem; color: #94a3b8;">min</span></div>
                <div class="metric-sub">Avg Speed: {effective_speed:.1f} km/h</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Operational Advisory Banner
    advisories = []
    if traffic_level == "High":
        advisories.append("⚠️ **High Traffic Warning**: Congestion adds significant travel delay (+11.5 min).")
    if weather_condition in ["Snowy", "Rainy"]:
        advisories.append(f"🌧️ **Adverse Weather Alert**: {weather_condition} conditions add road transit buffer.")
    if distance_km > 15.0:
        advisories.append("📍 **Long Haul Route**: Distances over 15 km carry higher variance in arrival times.")

    if advisories:
        for adv in advisories:
            st.warning(adv)
    else:
        st.success("✅ **Optimal Delivery Conditions**: Route and weather parameters are favorable for timely delivery.")

    # Visual Factor Breakdown & Explanation
    st.markdown("#### 🔍 Explainability: Factor Contribution Breakdown")
    st.caption(
        "Each factor represents the exact addition or subtraction in minutes compared to average baseline conditions."
    )

    if "baseline_intercept_min" in breakdown:
        factors = [
            ("Base Baseline Mean", breakdown["baseline_intercept_min"]),
            ("Distance Impact", breakdown["distance_impact_min"]),
            ("Kitchen Prep", breakdown["preparation_impact_min"]),
            (f"Traffic ({traffic_level})", breakdown["traffic_impact_min"]),
            (f"Weather ({weather_condition})", breakdown["weather_impact_min"]),
            ("Courier Experience", breakdown["courier_exp_impact_min"]),
            ("Vehicle & Time Adjust", breakdown["vehicle_impact_min"] + breakdown["time_of_day_impact_min"]),
        ]

        # Horizontal Bar Chart of Impacts
        fig, ax = plt.subplots(figsize=(10, 4.2))
        names = [f[0] for f in factors]
        values = [f[1] for f in factors]
        colors = ["#3b82f6" if i == 0 else ("#ef4444" if v > 0 else "#10b981") for i, v in enumerate(values)]

        bars = ax.barh(names, values, color=colors, edgecolor="black", alpha=0.85)
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Time Impact (Minutes)", fontsize=11, fontweight="bold")
        ax.set_title("Feature Impact on Predicted Delivery Time", fontsize=12, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

        for bar, val in zip(bars, values):
            offset = 0.5 if val >= 0 else -0.5
            ha = "left" if val >= 0 else "right"
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.1f} min",
                va="center",
                ha=ha,
                fontsize=9.5,
                fontweight="bold",
            )

        ax.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# =========================================================
# Page 2: 📁 Batch Order Predictions
# =========================================================
elif nav_choice == "📁 Batch Order Predictions":
    st.markdown('<p class="main-header">📁 Batch Order Predictions</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Upload a CSV of delivery orders or load the benchmark test dataset to generate bulk predictions.</p>',
        unsafe_allow_html=True,
    )

    batch_file = st.file_uploader(
        "Upload Orders CSV",
        type=["csv"],
        help="Upload CSV with columns: Distance_km, Weather, Traffic_Level, Preparation_Time_min, etc.",
    )

    col_btn1, col_btn2 = st.columns([1, 3])
    load_test_data = col_btn1.button("📂 Load Benchmark Test Split (100 Orders)", use_container_width=True)

    df_batch = None
    if batch_file is not None:
        try:
            df_batch = pd.read_csv(batch_file)
            st.success(f"Successfully loaded {len(df_batch)} records from uploaded CSV.")
        except Exception as e:
            st.error(f"Error reading uploaded CSV: {e}")
    elif load_test_data:
        test_path = os.path.join(PROJECT_ROOT, "data", "test_raw.csv")
        if os.path.exists(test_path):
            df_batch = pd.read_csv(test_path)
            st.session_state["batch_data"] = df_batch
            st.success(f"Loaded {len(df_batch)} benchmark test records.")
        else:
            st.error("Test data file not found at: " + test_path)
    elif "batch_data" in st.session_state:
        df_batch = st.session_state["batch_data"]

    if df_batch is not None:
        st.markdown("#### Input Data Preview")
        st.dataframe(df_batch.head(5), use_container_width=True)

        with st.spinner("Executing predictions across batch..."):
            results = predict_delivery_time(df_batch, model=model, confidence_level=0.90)

            df_results = df_batch.copy()
            df_results["predicted_delivery_time_min"] = [r["predicted_delivery_time_min"] for r in results]
            df_results["ci_lower_min"] = [r["confidence_interval"]["lower_bound_min"] for r in results]
            df_results["ci_upper_min"] = [r["confidence_interval"]["upper_bound_min"] for r in results]

        # Batch Summary KPI
        mean_p = df_results["predicted_delivery_time_min"].mean()
        min_p = df_results["predicted_delivery_time_min"].min()
        max_p = df_results["predicted_delivery_time_min"].max()

        st.markdown("#### Batch Summary Statistics")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Total Processed", len(df_results))
        b2.metric("Mean Predicted Time", f"{mean_p:.1f} min")
        b3.metric("Min Predicted Time", f"{min_p:.1f} min")
        b4.metric("Max Predicted Time", f"{max_p:.1f} min")

        # Histogram of predictions
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.hist(
            df_results["predicted_delivery_time_min"],
            bins=20,
            color="#3b82f6",
            edgecolor="black",
            alpha=0.7,
        )
        ax.axvline(mean_p, color="red", linestyle="--", linewidth=1.5, label=f"Mean: {mean_p:.1f} min")
        ax.set_title("Distribution of Batch Predicted Delivery Times", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Delivery Time (min)")
        ax.set_ylabel("Order Count")
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.5)
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("#### Detailed Predictions Table")
        st.dataframe(df_results, use_container_width=True)

        # Download CSV
        csv_data = df_results.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Predictions as CSV",
            data=csv_data,
            file_name="food_delivery_predictions.csv",
            mime="text/csv",
        )


# =========================================================
# Page 3: 📊 Model Evaluation & Benchmarks
# =========================================================
elif nav_choice == "📊 Model Evaluation & Benchmarks":
    st.markdown('<p class="main-header">📊 Model Performance & Diagnostics</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Evaluation benchmarks, cross-validation metrics, error diagnostics, and feature importance.</p>',
        unsafe_allow_html=True,
    )

    # Metric Comparison Cards
    st.markdown("### 🎯 Regression Performance Summary")
    vm = metrics["validation_metrics"]
    tm = metrics["test_metrics"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Validation MAE", f"{vm['mae']:.2f} min", delta=f"-{tm['mae'] - vm['mae']:.2f} vs Test")
    m2.metric("Validation RMSE", f"{vm['rmse']:.2f} min")
    m3.metric("Validation R² Score", f"{vm['r2']:.4f}")
    m4.metric("Validation MAPE", f"{vm['mape']:.2f}%")

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Test MAE", f"{tm['mae']:.2f} min")
    t2.metric("Test RMSE", f"{tm['rmse']:.2f} min")
    t3.metric("Test R² Score", f"{tm['r2']:.4f}")
    t4.metric("Test MAPE", f"{tm['mape']:.2f}%")

    st.markdown("---")

    # Evaluation Plots
    eval_dir = os.path.join(PROJECT_ROOT, "visualizations", "evaluation")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 Actual vs Predicted",
            "📉 Residual Distribution",
            "🌟 Feature Importance",
            "🏆 Model Benchmark Comparison",
        ]
    )

    with tab1:
        st.markdown("#### Actual vs Predicted Delivery Times")
        st.caption(
            "Points along the red dashed identity line indicate perfect predictions. Notice the tight fit across both validation (R²=0.84) and test (R²=0.77) splits."
        )
        img_path = os.path.join(eval_dir, "actual_vs_predicted.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)

    with tab2:
        st.markdown("#### Residual Diagnostics & Homoscedasticity")
        st.caption(
            "Residuals are centered near zero with symmetric normal distribution, confirming no systematic bias or heteroscedastic error."
        )
        img_path = os.path.join(eval_dir, "residual_distribution.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)

    with tab3:
        st.markdown("#### Standardized Feature Importance (Linear Coefficients)")
        st.caption(
            "Delivery distance (+17.4 min impact) is the dominant driver of delivery duration, followed by Snowy weather (+8.7 min), Kitchen Prep Time (+6.7 min), and High Traffic (+5.8 min)."
        )
        img_path = os.path.join(eval_dir, "feature_importance.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)

    with tab4:
        st.markdown("#### Candidate Model Benchmark Comparison")
        st.caption(
            "6 regression models were benchmarked with 5-fold cross validation. Linear regularized models outperformed complex tree models due to strong linear distance relationship."
        )
        img_path = os.path.join(eval_dir, "model_comparison.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)

        # Comparison JSON Table
        try:
            comp_data = get_cached_comparison()
            df_comp = pd.DataFrame.from_dict(comp_data, orient="index")
            st.markdown("##### Detailed Benchmark Metrics")
            st.dataframe(df_comp, use_container_width=True)
        except Exception:
            pass


# =========================================================
# Page 4: 🔍 Exploratory Data Analysis (EDA)
# =========================================================
elif nav_choice == "🔍 Exploratory Data Analysis (EDA)":
    st.markdown('<p class="main-header">🔍 Exploratory Data Analysis (EDA)</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Key patterns, correlations, and feature distributions discovered in the food delivery dataset.</p>',
        unsafe_allow_html=True,
    )

    eda_dir = os.path.join(PROJECT_ROOT, "visualizations", "eda")

    eda_tab1, eda_tab2, eda_tab3, eda_tab4 = st.tabs(
        [
            "🛣️ Distance & Prep Time",
            "🚦 Traffic & Weather Impact",
            "🛵 Vehicle & Time of Day",
            "📊 Correlation Heatmap & Distributions",
        ]
    )

    with eda_tab1:
        st.markdown("#### Distance & Preparation Time Relationships")
        c1, c2 = st.columns(2)
        with c1:
            p1 = os.path.join(eda_dir, "delivery_time_vs_distance.png")
            if os.path.exists(p1):
                st.image(p1, caption="Delivery Time vs Distance (km) - Pearson r = +0.781", use_container_width=True)
        with c2:
            p2 = os.path.join(eda_dir, "prep_time_relationship.png")
            if os.path.exists(p2):
                st.image(p2, caption="Delivery Time vs Preparation Time (min) - Pearson r = +0.307", use_container_width=True)

    with eda_tab2:
        st.markdown("#### Impact of Congestion & Meteorology")
        c3, c4 = st.columns(2)
        with c3:
            p3 = os.path.join(eda_dir, "traffic_level_impact.png")
            if os.path.exists(p3):
                st.image(p3, caption="Traffic Congestion Impact on Delivery Times", use_container_width=True)
        with c4:
            p4 = os.path.join(eda_dir, "weather_condition_impact.png")
            if os.path.exists(p4):
                st.image(p4, caption="Weather Condition Impact on Delivery Times", use_container_width=True)

    with eda_tab3:
        st.markdown("#### Fleet Vehicle & Dispatch Time Dynamics")
        p5 = os.path.join(eda_dir, "vehicle_and_time_impact.png")
        if os.path.exists(p5):
            st.image(p5, caption="Vehicle Type & Time of Day Distributions", use_container_width=True)

    with eda_tab4:
        st.markdown("#### Correlation Heatmap & Delivery Time Distribution")
        c5, c6 = st.columns(2)
        with c5:
            p6 = os.path.join(eda_dir, "correlation_matrix.png")
            if os.path.exists(p6):
                st.image(p6, caption="Feature Correlation Matrix Heatmap", use_container_width=True)
        with c6:
            p7 = os.path.join(eda_dir, "delivery_time_distribution.png")
            if os.path.exists(p7):
                st.image(p7, caption="Target Delivery Time Distribution (Mean ~56.7 min)", use_container_width=True)


# =========================================================
# Page 5: ℹ️ System Architecture & CLI
# =========================================================
elif nav_choice == "ℹ️ System Architecture & CLI":
    st.markdown('<p class="main-header">ℹ️ System Architecture & CLI Guide</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Production ML pipeline design, CLI usage reference, and programmatic integration.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### 🏗️ Machine Learning Pipeline Architecture
        ```
        Raw Order Inputs
          │
          ├── Numerical Features (Distance, Prep Time, Courier Experience)
          │     └── SimpleImputer(median) ──► StandardScaler()
          │
          ├── Ordinal Features (Traffic_Level: Low=0, Medium=1, High=2)
          │     └── SimpleImputer(most_frequent) ──► OrdinalEncoder()
          │
          └── Nominal Features (Weather, Time_of_Day, Vehicle_Type)
                └── SimpleImputer(most_frequent) ──► OneHotEncoder(drop='first')
                      │
                      ▼
             ColumnTransformer (13 encoded dimensions)
                      │
                      ▼
             Tuned Lasso Regressor (alpha=0.02)
                      │
                      ▼
             Predicted Delivery Time (min) + 90% Confidence Interval
        ```

        ---
        ### 💻 Command-Line Interface (CLI) Usage

        A standalone CLI is provided at `predict.py` for headless operations, batch predictions, and integration into existing delivery dispatch services:

        ```bash
        # Single order prediction with formatted output:
        python predict.py --distance 8.5 --traffic High --weather Rainy --prep_time 15

        # Output in JSON format for microservice pipelines:
        python predict.py --distance 5.0 --traffic Medium --weather Clear --prep_time 20 --json

        # Batch prediction on CSV file:
        python predict.py --batch data/test_raw.csv --output predictions.csv

        # Adjust prediction interval confidence level (e.g. 95%):
        python predict.py --distance 10.0 --traffic Low --weather Snowy --confidence 0.95
        ```

        ---
        ### 🐍 Python Programmatic Usage
        ```python
        from src.model import load_best_model, predict_delivery_time

        # Load end-to-end pipeline
        model = load_best_model()

        # Single order prediction
        order = {
            "Distance_km": 7.5,
            "Traffic_Level": "High",
            "Weather": "Rainy",
            "Preparation_Time_min": 18.0,
            "Time_of_Day": "Evening",
            "Vehicle_Type": "Scooter",
            "Courier_Experience_yrs": 3.0
        }

        result = predict_delivery_time(order, model=model, confidence_level=0.90)
        print(result["predicted_delivery_time_min"])
        print(result["confidence_interval"])
        ```
        """
    )
