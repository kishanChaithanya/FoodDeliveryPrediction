#!/usr/bin/env python3
"""
Food Delivery Time Prediction CLI.
Provides programmatic and command-line predictions with confidence intervals,
factor breakdowns, input validation, and batch processing support.

Usage examples:
  python predict.py --distance 8.5 --traffic High --weather Rainy --prep_time 15
  python predict.py --distance 5.0 --traffic Medium --weather Clear --prep_time 20 --json
  python predict.py --batch data/test_raw.csv --output predictions.csv
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from src.model import (
    DEFAULT_MODEL_PATH,
    format_input,
    load_best_model,
    predict_delivery_time,
)
from src.preprocessing import (
    NOMINAL_CATEGORIES,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORIES,
    ORDINAL_FEATURES,
)

VALID_TRAFFIC = ["Low", "Medium", "High"]
VALID_WEATHER = ["Clear", "Rainy", "Foggy", "Snowy", "Windy"]
VALID_TIME_OF_DAY = ["Morning", "Afternoon", "Evening", "Night"]
VALID_VEHICLE = ["Bike", "Scooter", "Car"]


def normalize_category(value: Optional[str], valid_options: List[str], field_name: str) -> str:
    """Case-insensitive normalizer for categorical input values."""
    if value is None:
        return valid_options[0]
    val_clean = str(value).strip().lower()
    for option in valid_options:
        if val_clean == option.lower():
            return option
    raise ValueError(
        f"Invalid value '{value}' for {field_name}. Allowed choices are: {', '.join(valid_options)}"
    )


def validate_numeric(value: Any, field_name: str, min_val: float = 0.0, max_val: Optional[float] = None) -> float:
    """Validates that a numeric argument is within acceptable bounds."""
    try:
        val = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid numeric input for {field_name}: '{value}'. Must be a valid number.")

    if val < min_val:
        raise ValueError(f"{field_name} must be >= {min_val}, but received {val}.")
    if max_val is not None and val > max_val:
        raise ValueError(f"{field_name} must be <= {max_val}, but received {val}.")
    return val


def compute_factor_breakdown(input_dict: Dict[str, Any], model: Any) -> Dict[str, Any]:
    """
    Computes exact linear feature contributions to the prediction.
    Decomposes the final prediction into:
      - Baseline constant (Intercept)
      - Distance impact
      - Kitchen Prep impact
      - Courier Experience impact
      - Traffic impact
      - Weather impact
      - Vehicle & Time of Day adjustments
    """
    try:
        preprocessor = model.named_steps["preprocessor"]
        regressor = model.named_steps["regressor"]

        df_input = format_input(input_dict)
        X_trans = preprocessor.transform(df_input)
        feat_names = preprocessor.get_feature_names_out()
        coefs = regressor.coef_
        intercept = float(regressor.intercept_)

        contributions = dict(zip(feat_names, (X_trans[0] * coefs).tolist()))

        dist_impact = contributions.get("Distance_km", 0.0)
        prep_impact = contributions.get("Preparation_Time_min", 0.0)
        exp_impact = contributions.get("Courier_Experience_yrs", 0.0)
        traffic_impact = contributions.get("Traffic_Level", 0.0)

        weather_impact = sum(v for k, v in contributions.items() if k.startswith("Weather_"))
        tod_impact = sum(v for k, v in contributions.items() if k.startswith("Time_of_Day_"))
        veh_impact = sum(v for k, v in contributions.items() if k.startswith("Vehicle_Type_"))

        sum_contributions = sum(contributions.values())
        raw_prediction = intercept + sum_contributions

        return {
            "baseline_intercept_min": round(intercept, 2),
            "distance_impact_min": round(dist_impact, 2),
            "preparation_impact_min": round(prep_impact, 2),
            "traffic_impact_min": round(traffic_impact, 2),
            "weather_impact_min": round(weather_impact, 2),
            "courier_exp_impact_min": round(exp_impact, 2),
            "time_of_day_impact_min": round(tod_impact, 2),
            "vehicle_impact_min": round(veh_impact, 2),
            "raw_sum_min": round(raw_prediction, 2),
            "detailed_contributions": {k: round(v, 2) for k, v in contributions.items()},
        }
    except Exception as e:
        return {"error": f"Could not calculate factor breakdown: {e}"}


def format_text_output(
    input_data: Dict[str, Any],
    prediction_result: Dict[str, Any],
    breakdown: Optional[Dict[str, Any]] = None,
) -> str:
    """Creates a clean, human-readable terminal output table."""
    pred_min = prediction_result["predicted_delivery_time_min"]
    hours = int(pred_min // 60)
    mins = int(round(pred_min % 60))
    time_str = f"{pred_min:.1f} minutes"
    if hours > 0:
        time_str += f" ({hours} hr {mins} min)"

    ci = prediction_result.get("confidence_interval", {})
    lower = ci.get("lower_bound_min", "N/A")
    upper = ci.get("upper_bound_min", "N/A")
    conf_level = ci.get("confidence_level", "90%")

    lines = [
        "",
        "=" * 70,
        "          FOOD DELIVERY TIME PREDICTION SERVICE",
        "=" * 70,
        "Order Parameters:",
        f"  • Distance:               {input_data['Distance_km']:.2f} km",
        f"  • Traffic Level:          {input_data['Traffic_Level']}",
        f"  • Weather Condition:      {input_data['Weather']}",
        f"  • Preparation Time:       {input_data['Preparation_Time_min']:.1f} min",
        f"  • Time of Day:            {input_data['Time_of_Day']}",
        f"  • Vehicle Type:           {input_data['Vehicle_Type']}",
        f"  • Courier Experience:     {input_data['Courier_Experience_yrs']:.1f} years",
        "-" * 70,
        "Prediction Result:",
        f"  ▶ PREDICTED DELIVERY TIME: {time_str}",
        f"  ▶ {conf_level} Confidence Range:   [{lower} – {upper} minutes]",
    ]

    if breakdown and "baseline_intercept_min" in breakdown:
        lines.extend([
            "-" * 70,
            "Factor Impact Breakdown (relative to average conditions):",
            f"  • Baseline Mean Time:     {breakdown['baseline_intercept_min']:+.1f} min",
            f"  • Distance Impact:        {breakdown['distance_impact_min']:+.1f} min",
            f"  • Kitchen Prep Impact:    {breakdown['preparation_impact_min']:+.1f} min",
            f"  • Traffic Impact:         {breakdown['traffic_impact_min']:+.1f} min ({input_data['Traffic_Level']})",
            f"  • Weather Impact:         {breakdown['weather_impact_min']:+.1f} min ({input_data['Weather']})",
            f"  • Courier Experience:     {breakdown['courier_exp_impact_min']:+.1f} min",
            f"  • Vehicle & Time Adjust:  {breakdown['vehicle_impact_min'] + breakdown['time_of_day_impact_min']:+.1f} min",
        ])

    lines.extend([
        "=" * 70,
        "",
    ])
    return "\n".join(lines)


def run_batch_prediction(
    batch_csv_path: str,
    model: Any,
    confidence_level: float = 0.90,
    output_path: Optional[str] = None,
    as_json: bool = False,
) -> int:
    """Executes predictions for an entire CSV file and prints/saves results."""
    if not os.path.exists(batch_csv_path):
        print(f"Error: Batch CSV file not found: {batch_csv_path}", file=sys.stderr)
        return 1

    try:
        df_batch = pd.read_csv(batch_csv_path)
    except Exception as e:
        print(f"Error reading CSV file '{batch_csv_path}': {e}", file=sys.stderr)
        return 1

    print(f"Loaded {len(df_batch)} orders from {batch_csv_path}")

    # Predict
    results = predict_delivery_time(df_batch, model=model, confidence_level=confidence_level)

    df_out = df_batch.copy()
    df_out["predicted_delivery_time_min"] = [r["predicted_delivery_time_min"] for r in results]
    df_out["ci_lower_min"] = [r["confidence_interval"]["lower_bound_min"] for r in results]
    df_out["ci_upper_min"] = [r["confidence_interval"]["upper_bound_min"] for r in results]

    summary = {
        "total_records": len(df_batch),
        "mean_predicted_delivery_min": round(float(df_out["predicted_delivery_time_min"].mean()), 2),
        "min_predicted_delivery_min": round(float(df_out["predicted_delivery_time_min"].min()), 2),
        "max_predicted_delivery_min": round(float(df_out["predicted_delivery_time_min"].max()), 2),
        "confidence_level": f"{int(confidence_level * 100)}%",
    }

    if as_json:
        payload = {
            "summary": summary,
            "predictions": df_out.to_dict(orient="records"),
        }
        json_str = json.dumps(payload, indent=2)
        if output_path:
            with open(output_path, "w") as f:
                f.write(json_str)
            print(f"Batch predictions saved to {output_path}")
        else:
            print(json_str)
    else:
        print("\nBatch Prediction Summary:")
        for k, v in summary.items():
            print(f"  • {k}: {v}")

        # Show first 5 records preview
        preview_cols = [
            col
            for col in [
                "Distance_km",
                "Traffic_Level",
                "Weather",
                "Preparation_Time_min",
                "predicted_delivery_time_min",
                "ci_lower_min",
                "ci_upper_min",
            ]
            if col in df_out.columns
        ]
        print("\nPreview of Predictions (first 5 records):")
        print(df_out[preview_cols].head(5).to_string(index=False))

        if output_path:
            df_out.to_csv(output_path, index=False)
            print(f"\nAll {len(df_out)} predictions saved to: {output_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Builds CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Predict food delivery time (in minutes) using the trained ML model pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Core required / feature arguments
    feat_group = parser.add_argument_group("Single Order Prediction Arguments")
    feat_group.add_argument(
        "--distance",
        "-d",
        type=float,
        default=5.0,
        help="Delivery distance in kilometers (e.g., 8.5)",
    )
    feat_group.add_argument(
        "--traffic",
        "-t",
        type=str,
        default="Medium",
        help="Traffic level: Low, Medium, or High",
    )
    feat_group.add_argument(
        "--weather",
        "-w",
        type=str,
        default="Clear",
        help="Weather condition: Clear, Rainy, Foggy, Snowy, or Windy",
    )
    feat_group.add_argument(
        "--prep_time",
        "-p",
        "--prep-time",
        dest="prep_time",
        type=float,
        default=15.0,
        help="Restaurant food preparation time in minutes",
    )
    feat_group.add_argument(
        "--time_of_day",
        "--time-of-day",
        dest="time_of_day",
        type=str,
        default="Evening",
        help="Time of day: Morning, Afternoon, Evening, or Night",
    )
    feat_group.add_argument(
        "--vehicle",
        "--vehicle_type",
        "-v",
        dest="vehicle",
        type=str,
        default="Scooter",
        help="Courier vehicle type: Bike, Scooter, or Car",
    )
    feat_group.add_argument(
        "--experience",
        "--courier_exp",
        "-e",
        dest="experience",
        type=float,
        default=3.0,
        help="Courier delivery experience in years",
    )

    # General configuration arguments
    cfg_group = parser.add_argument_group("Configuration & Output Options")
    cfg_group.add_argument(
        "--confidence",
        "-c",
        type=float,
        default=0.90,
        help="Prediction interval confidence level (e.g., 0.90 for 90%%, 0.95 for 95%%)",
    )
    cfg_group.add_argument(
        "--json",
        "-j",
        action="store_true",
        help="Format output as JSON",
    )
    cfg_group.add_argument(
        "--no-explain",
        action="store_true",
        help="Disable factor breakdown calculation in text output",
    )
    cfg_group.add_argument(
        "--batch",
        "-b",
        type=str,
        help="Path to CSV file containing orders for batch prediction",
    )
    cfg_group.add_argument(
        "--output",
        "-o",
        type=str,
        help="Optional file path to save prediction output (.csv or .json)",
    )
    cfg_group.add_argument(
        "--model_path",
        "-m",
        type=str,
        default=None,
        help="Optional path to model joblib pipeline artifact",
    )

    return parser


def main() -> int:
    """CLI execution entrypoint."""
    parser = build_parser()
    args = parser.parse_args()

    # Load model
    try:
        model = load_best_model(model_path=args.model_path)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        return 1

    # Validate confidence level
    try:
        conf_level = validate_numeric(args.confidence, "confidence", min_val=0.50, max_val=0.99)
    except ValueError as e:
        print(f"Validation Error: {e}", file=sys.stderr)
        return 1

    # Batch prediction flow
    if args.batch:
        return run_batch_prediction(
            batch_csv_path=args.batch,
            model=model,
            confidence_level=conf_level,
            output_path=args.output,
            as_json=args.json,
        )

    # Single order validation
    try:
        distance = validate_numeric(args.distance, "distance", min_val=0.01, max_val=100.0)
        prep_time = validate_numeric(args.prep_time, "prep_time", min_val=0.0, max_val=180.0)
        experience = validate_numeric(args.experience, "experience", min_val=0.0, max_val=40.0)

        traffic = normalize_category(args.traffic, VALID_TRAFFIC, "traffic")
        weather = normalize_category(args.weather, VALID_WEATHER, "weather")
        time_of_day = normalize_category(args.time_of_day, VALID_TIME_OF_DAY, "time_of_day")
        vehicle = normalize_category(args.vehicle, VALID_VEHICLE, "vehicle")
    except ValueError as e:
        print(f"Input Validation Error: {e}", file=sys.stderr)
        return 1

    input_payload = {
        "Distance_km": distance,
        "Traffic_Level": traffic,
        "Weather": weather,
        "Preparation_Time_min": prep_time,
        "Time_of_Day": time_of_day,
        "Vehicle_Type": vehicle,
        "Courier_Experience_yrs": experience,
    }

    try:
        pred_res = predict_delivery_time(input_payload, model=model, confidence_level=conf_level)
        breakdown = None if args.no_explain else compute_factor_breakdown(input_payload, model=model)
    except Exception as e:
        print(f"Prediction Error: {e}", file=sys.stderr)
        return 1

    if args.json:
        output_payload = {
            "status": "success",
            "inputs": input_payload,
            "prediction": pred_res,
        }
        if breakdown:
            output_payload["factor_breakdown"] = breakdown

        json_out = json.dumps(output_payload, indent=2)
        if args.output:
            with open(args.output, "w") as f:
                f.write(json_out)
            print(f"Saved JSON prediction output to: {args.output}")
        else:
            print(json_out)
    else:
        text_out = format_text_output(input_payload, pred_res, breakdown)
        if args.output:
            with open(args.output, "w") as f:
                f.write(text_out)
            print(f"Saved prediction output to: {args.output}")
        else:
            print(text_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
