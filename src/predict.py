#!/usr/bin/env python3
"""
predict.py — RUL Prediction Module for AeroSight MRO Copilot.

Provides `predict_rul(unit_id)` which loads the demo unit's sensor history
and returns a prediction dict with RUL and health status.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "rul_model.pkl")
FEATURE_META_PATH = os.path.join(ROOT, "models", "feature_list.json")
DEMO_UNIT_PATH = os.path.join(ROOT, "data", "demo_unit.json")

# ── lazy-loaded globals ──────────────────────────────────────────────────────
_model = None
_feature_meta = None
_demo_unit = None


def _load_resources():
    """Load model, feature metadata, and demo unit data (once)."""
    global _model, _feature_meta, _demo_unit
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    if _feature_meta is None:
        with open(FEATURE_META_PATH, "r") as f:
            _feature_meta = json.load(f)
    if _demo_unit is None:
        with open(DEMO_UNIT_PATH, "r") as f:
            _demo_unit = json.load(f)


def _classify_health(rul: float) -> str:
    """Map RUL to health status."""
    if rul < 25:
        return "Critical"
    elif rul < 75:
        return "Warning"
    else:
        return "Healthy"


def _build_features_from_history(
    sensor_history: list[dict],
    active_sensors: list[str],
    feature_columns: list[str],
    window: int = 5,
) -> pd.DataFrame:
    """
    Reconstruct the feature vector from raw sensor history.

    Takes the full sensor time-series, computes rolling stats,
    and returns a single-row DataFrame for the last cycle.
    """
    df = pd.DataFrame(sensor_history)
    df = df.sort_values("time_in_cycles")

    # Rolling features
    for col in active_sensors:
        rolling = df[col].rolling(window=window, min_periods=1)
        df[f"{col}_rmean"] = rolling.mean()
        df[f"{col}_rstd"] = rolling.std().fillna(0)

    # Return only the last row with the expected feature columns
    last_row = df.iloc[[-1]]
    return last_row[feature_columns]


def predict_rul(unit_id: int) -> dict:
    """
    Predict Remaining Useful Life for a given unit.

    For the demo, unit_id must match the demo unit stored in
    data/demo_unit.json. In production, this would query a live
    sensor database.

    Parameters
    ----------
    unit_id : int
        Engine unit identifier.

    Returns
    -------
    dict
        {
            "unit_id": int,
            "predicted_rul": float,
            "engine_health_status": str,  # "Critical" | "Warning" | "Healthy"
        }
    """
    _load_resources()

    # For the hackathon demo, we use the pre-selected demo unit
    if unit_id == _demo_unit["unit_number"]:
        features = _build_features_from_history(
            sensor_history=_demo_unit["sensor_history"],
            active_sensors=_feature_meta["active_sensors"],
            feature_columns=_feature_meta["feature_columns"],
            window=_feature_meta.get("rolling_window", 5),
        )
        predicted_rul = float(_model.predict(features)[0])
    else:
        raise ValueError(
            f"Unit {unit_id} not found. "
            f"Demo unit is {_demo_unit['unit_number']}. "
            "In production, this would query the sensor database."
        )

    return {
        "unit_id": unit_id,
        "predicted_rul": round(predicted_rul, 2),
        "engine_health_status": _classify_health(predicted_rul),
    }


# ── quick smoke test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    _load_resources()
    demo_id = _demo_unit["unit_number"]
    result = predict_rul(demo_id)
    print(f"predict_rul({demo_id}) →")
    print(json.dumps(result, indent=2))
