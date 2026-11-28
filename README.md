# 🍔 Food Delivery Time Prediction System

A complete, production-ready Machine Learning system predicting food delivery durations in minutes. Features an interactive web application built with Streamlit, a robust command-line prediction interface (CLI), automated data preprocessing, multi-model regression benchmarking, and confidence interval estimation.

---

## 📌 Project Overview

Accurately predicting food delivery times is essential for customer satisfaction, courier dispatch optimization, and kitchen workload scheduling. This project uses historical order telemetry to forecast the total delivery duration (in minutes) based on distance, traffic congestion, weather conditions, preparation times, time of day, vehicle types, and courier experience.

### 🏆 Champion Model Performance
- **Selected Model:** Tuned Lasso Regressor ($\alpha = 0.02$) with ColumnTransformer Pipeline
- **Validation Metrics:**
  - **MAE:** $5.36$ minutes
  - **RMSE:** $7.36$ minutes
  - **$R^2$ Score:** $0.8375$
  - **MAPE:** $9.34\%$
- **Test Set Metrics:**
  - **MAE:** $6.82$ minutes
  - **RMSE:** $10.50$ minutes
  - **$R^2$ Score:** $0.7702$
  - **MAPE:** $11.43\%$

---

## 📁 Repository Structure

```
FoodDeliveryPrediction/
├── Food_Delivery_Times.csv        # Historical dataset (1,000 records)
├── requirements.txt               # Environment dependencies
├── predict.py                     # Standalone CLI prediction utility with explainability
├── app.py                         # Interactive Streamlit Web Application
├── src/
│   ├── preprocessing.py           # Preprocessing pipeline & ColumnTransformer definition
│   └── model.py                   # Model loading, inference, & confidence interval utilities
├── models/
│   ├── best_delivery_model.joblib # Production pipeline artifact (preprocessor + model)
│   ├── preprocessor.joblib        # Fitted ColumnTransformer transformer
│   ├── best_delivery_model_metrics.json # Full evaluation metric dictionary
│   └── model_comparison.json     # Benchmark comparisons across 6 model families
├── data/                          # Train/validation/test splits (raw & preprocessed)
├── tests/
│   ├── test_preprocessing.py      # Unit tests for preprocessing & data splits
│   ├── test_model.py              # Unit tests for model inference & domain heuristics
│   └── test_predict.py            # Unit tests for CLI interface, JSON, & batch execution
└── visualizations/
    ├── eda/                       # Exploratory Data Analysis charts (distributions, heatmaps)
    └── evaluation/                # Model evaluation plots (residuals, importance, comparison)
```

---

## 🚀 Quick Start

### 1. Setup Virtual Environment
```bash
cd /Users/kishan/projects/FoodDeliveryPrediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 💻 Command-Line Interface (CLI)

The `predict.py` script provides headless, scriptable predictions with input validation, confidence intervals, and factor contribution breakdowns.

### Single Prediction (Formatted Text)
```bash
python predict.py --distance 8.5 --traffic High --weather Rainy --prep_time 15
```

**Output:**
```
======================================================================
          FOOD DELIVERY TIME PREDICTION SERVICE
======================================================================
Order Parameters:
  • Distance:               8.50 km
  • Traffic Level:          High
  • Weather Condition:      Rainy
  • Preparation Time:       15.0 min
  • Time of Day:            Evening
  • Vehicle Type:           Scooter
  • Courier Experience:     3.0 years
----------------------------------------------------------------------
Prediction Result:
  ▶ PREDICTED DELIVERY TIME: 60.1 minutes (1 hr 0 min)
  ▶ 90% Confidence Range:   [48.0 – 72.2 minutes]
----------------------------------------------------------------------
Factor Impact Breakdown (relative to average conditions):
  • Baseline Mean Time:     +49.5 min
  • Distance Impact:        -4.5 min
  • Kitchen Prep Impact:    -1.9 min
  • Traffic Impact:         +11.5 min (High)
  • Weather Impact:         +4.5 min (Rainy)
  • Courier Experience:     +1.1 min
  • Vehicle & Time Adjust:  -0.1 min
======================================================================
```

### JSON Mode (For Microservices & APIs)
```bash
python predict.py --distance 5.0 --traffic Medium --weather Clear --prep_time 20 --json
```

### Batch Prediction
Process an entire CSV of incoming orders:
```bash
python predict.py --batch data/test_raw.csv --output predictions.csv
```

### Available CLI Flags
| Flag | Description | Default | Allowed Values |
|------|-------------|---------|----------------|
| `--distance`, `-d` | Delivery distance in km | `5.0` | Positive float |
| `--traffic`, `-t` | Traffic congestion | `Medium` | `Low`, `Medium`, `High` |
| `--weather`, `-w` | Weather condition | `Clear` | `Clear`, `Rainy`, `Foggy`, `Snowy`, `Windy` |
| `--prep_time`, `-p` | Kitchen prep time (min) | `15.0` | $\ge 0$ |
| `--time_of_day` | Dispatch time window | `Evening` | `Morning`, `Afternoon`, `Evening`, `Night` |
| `--vehicle`, `-v` | Courier vehicle type | `Scooter` | `Bike`, `Scooter`, `Car` |
| `--experience`, `-e` | Courier experience (yrs) | `3.0` | $\ge 0$ |
| `--confidence`, `-c` | Confidence interval | `0.90` | $0.50$ to $0.99$ |
| `--json`, `-j` | Output as JSON | `False` | Flag |
| `--batch`, `-b` | Batch CSV file path | None | File path |
| `--output`, `-o` | Output file path | None | File path |

---

## 🌐 Interactive Web Application (Streamlit)

Launch the interactive dashboard:
```bash
streamlit run app.py
```

### App Features:
1. **🚀 Live Delivery Estimator:**
   - Sliders and dropdowns for all trip, weather, vehicle, and kitchen parameters.
   - 4 quick preset scenarios (Standard Lunch, Rainy Rush Hour, Snowy Long Distance, Quick Snack).
   - Real-time KPI cards displaying predicted delivery time, 90% confidence range, and transit vs prep breakdown.
   - Interactive waterfall factor impact breakdown chart.
2. **📁 Batch Order Predictions:**
   - Upload CSV orders or 1-click load the 100-sample benchmark test split.
   - Summary statistics and distribution histogram.
   - Download predicted dataset as CSV.
3. **📊 Model Evaluation & Benchmarks:**
   - Side-by-side comparison of Validation vs Test metrics (MAE, RMSE, $R^2$, MAPE).
   - Actual vs. Predicted scatter plot.
   - Residual distribution & homoscedasticity checks.
   - Standardized feature importance chart.
   - 6-model cross-validation comparison table.
4. **🔍 Exploratory Data Analysis (EDA):**
   - High-resolution charts showing distance correlations, traffic impacts, weather delays, and correlation heatmaps.
5. **ℹ️ System Architecture & CLI Guide:**
   - Technical pipeline diagrams and programmatic Python code snippets.

---

## 🧪 Running Unit Tests

Run the full automated test suite (19 passing unit tests):
```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py"
```
