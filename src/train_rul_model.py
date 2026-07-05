#!/usr/bin/env python3
"""
Train a RandomForestRegressor to predict Remaining Useful Life (RUL)
from NASA C-MAPSS FD001 turbofan engine sensor data.

Steps:
  1. Load train/test data
  2. Compute RUL labels (capped at 125)
  3. Feature engineering: rolling stats + drop low-variance sensors
  4. Unit-level train/val split
  5. Train model, report RMSE
  6. Save model, feature list, demo unit, and degradation plot
"""

import json
import os
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "models")
OUTPUT_DIR = os.path.join(ROOT, "outputs")

TRAIN_PATH = os.path.join(DATA_DIR, "train_FD001.txt")
TEST_PATH = os.path.join(DATA_DIR, "test_FD001.txt")
RUL_PATH = os.path.join(DATA_DIR, "RUL_FD001.txt")

# ── column schema ────────────────────────────────────────────────────────────
INDEX_COLS = ["unit_number", "time_in_cycles"]
SETTING_COLS = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

RUL_CAP = 125  # standard piece-wise RUL cap
WINDOW = 5     # rolling window size
VARIANCE_THRESHOLD = 1e-3  # for dropping near-zero-variance sensors


def load_data(path: str) -> pd.DataFrame:
    """Load a C-MAPSS space-delimited text file."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # Drop trailing NaN columns (some files have trailing spaces)
    df.dropna(axis=1, how="all", inplace=True)
    df.columns = ALL_COLS[: len(df.columns)]
    return df


def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Add RUL column: max_cycle - current_cycle, capped at RUL_CAP."""
    max_cycles = df.groupby("unit_number")["time_in_cycles"].max().rename("max_cycle")
    df = df.merge(max_cycles, on="unit_number")
    df["RUL"] = df["max_cycle"] - df["time_in_cycles"]
    df["RUL"] = df["RUL"].clip(upper=RUL_CAP)
    df.drop(columns=["max_cycle"], inplace=True)
    return df


def identify_low_variance_sensors(df: pd.DataFrame) -> list[str]:
    """Return sensor columns with near-zero variance (after min-max scaling)."""
    low_var = []
    for col in SENSOR_COLS:
        col_range = df[col].max() - df[col].min()
        if col_range == 0:
            low_var.append(col)
        else:
            normalised = (df[col] - df[col].min()) / col_range
            if normalised.var() < VARIANCE_THRESHOLD:
                low_var.append(col)
    return low_var


def add_rolling_features(df: pd.DataFrame, sensor_cols: list[str]) -> pd.DataFrame:
    """Add rolling mean and std over WINDOW cycles per unit per sensor."""
    rolling_dfs = []
    for unit_id, grp in df.groupby("unit_number"):
        grp = grp.sort_values("time_in_cycles")
        for col in sensor_cols:
            rolling = grp[col].rolling(window=WINDOW, min_periods=1)
            grp[f"{col}_rmean"] = rolling.mean()
            grp[f"{col}_rstd"] = rolling.std().fillna(0)
        rolling_dfs.append(grp)
    return pd.concat(rolling_dfs, ignore_index=True)


def build_feature_columns(sensor_cols: list[str]) -> list[str]:
    """Return full feature list: raw sensors + ops settings + rolling stats."""
    features = list(SETTING_COLS) + list(sensor_cols)
    for col in sensor_cols:
        features.append(f"{col}_rmean")
        features.append(f"{col}_rstd")
    return features


def main():
    print("=" * 60)
    print("  AeroSight — RUL Model Training Pipeline")
    print("=" * 60)

    # ── 1. Load data ─────────────────────────────────────────────────────
    print("\n[1/7] Loading training data …")
    train_df = load_data(TRAIN_PATH)
    print(f"  → {len(train_df)} rows, {train_df['unit_number'].nunique()} units")

    print("[1/7] Loading test data …")
    test_df = load_data(TEST_PATH)
    print(f"  → {len(test_df)} rows, {test_df['unit_number'].nunique()} units")

    # Load ground-truth RUL for test set
    rul_true = pd.read_csv(RUL_PATH, sep=r"\s+", header=None, engine="python")
    rul_true.columns = ["true_rul"]
    rul_true.index += 1  # unit numbers are 1-indexed
    rul_true.index.name = "unit_number"

    # ── 2. Compute RUL labels ────────────────────────────────────────────
    print("\n[2/7] Computing RUL labels …")
    train_df = compute_rul(train_df)
    print(f"  → RUL range: {train_df['RUL'].min()} – {train_df['RUL'].max()}")

    # ── 3. Feature engineering ───────────────────────────────────────────
    print("\n[3/7] Feature engineering …")
    low_var_sensors = identify_low_variance_sensors(train_df)
    active_sensors = [s for s in SENSOR_COLS if s not in low_var_sensors]
    print(f"  → Dropped {len(low_var_sensors)} low-variance sensors: {low_var_sensors}")
    print(f"  → Keeping {len(active_sensors)} sensors")

    train_df = add_rolling_features(train_df, active_sensors)
    feature_cols = build_feature_columns(active_sensors)
    print(f"  → Total features: {len(feature_cols)}")

    # ── 4. Unit-level train/val split ────────────────────────────────────
    print("\n[4/7] Splitting by unit number (80/20) …")
    units = train_df["unit_number"].unique()
    np.random.seed(42)
    np.random.shuffle(units)
    split_idx = int(0.8 * len(units))
    train_units = units[:split_idx]
    val_units = units[split_idx:]

    X_train = train_df[train_df["unit_number"].isin(train_units)][feature_cols]
    y_train = train_df[train_df["unit_number"].isin(train_units)]["RUL"]
    X_val = train_df[train_df["unit_number"].isin(val_units)][feature_cols]
    y_val = train_df[train_df["unit_number"].isin(val_units)]["RUL"]

    print(f"  → Train: {len(X_train)} rows ({len(train_units)} units)")
    print(f"  → Val:   {len(X_val)} rows ({len(val_units)} units)")

    # ── 5. Train model ───────────────────────────────────────────────────
    print("\n[5/7] Training RandomForestRegressor …")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred_val = model.predict(X_val)
    val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
    print(f"  ✓ Validation RMSE: {val_rmse:.2f} cycles")

    # ── 6. Save model + feature list ─────────────────────────────────────
    print("\n[6/7] Saving model & feature list …")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, "rul_model.pkl"))

    feature_meta = {
        "feature_columns": feature_cols,
        "active_sensors": active_sensors,
        "dropped_sensors": low_var_sensors,
        "rul_cap": RUL_CAP,
        "rolling_window": WINDOW,
    }
    with open(os.path.join(MODEL_DIR, "feature_list.json"), "w") as f:
        json.dump(feature_meta, f, indent=2)
    print("  ✓ models/rul_model.pkl")
    print("  ✓ models/feature_list.json")

    # ── 7. Demo unit selection & plot ────────────────────────────────────
    print("\n[7/7] Selecting demo unit (target ≈ 18 cycles RUL) …")

    # Prepare test features
    test_df_feat = add_rolling_features(test_df, active_sensors)

    # Predict RUL for each test unit at its last cycle
    demo_candidates = []
    for unit_id, grp in test_df_feat.groupby("unit_number"):
        grp = grp.sort_values("time_in_cycles")
        last_row = grp.iloc[[-1]][feature_cols]
        pred_rul = model.predict(last_row)[0]
        true_rul_val = rul_true.loc[unit_id, "true_rul"]
        demo_candidates.append({
            "unit_number": int(unit_id),
            "predicted_rul": float(pred_rul),
            "true_rul": int(true_rul_val),
            "num_cycles": int(len(grp)),
        })

    demo_df = pd.DataFrame(demo_candidates)

    # Find unit closest to predicted RUL ≈ 18
    demo_df["rul_diff"] = abs(demo_df["predicted_rul"] - 18)
    best = demo_df.sort_values("rul_diff").iloc[0]
    demo_unit_id = int(best["unit_number"])
    print(f"  → Selected unit {demo_unit_id}")
    print(f"    Predicted RUL: {best['predicted_rul']:.1f}")
    print(f"    True RUL:      {best['true_rul']}")

    # Full prediction curve for demo unit
    demo_grp = test_df_feat[test_df_feat["unit_number"] == demo_unit_id].copy()
    demo_grp = demo_grp.sort_values("time_in_cycles")
    demo_preds = model.predict(demo_grp[feature_cols])

    # Build demo_unit.json
    true_rul_at_end = int(rul_true.loc[demo_unit_id, "true_rul"])
    demo_unit_data = {
        "unit_number": demo_unit_id,
        "predicted_rul": round(float(best["predicted_rul"]), 2),
        "true_rul": true_rul_at_end,
        "engine_health_status": (
            "Critical" if best["predicted_rul"] < 25
            else "Warning" if best["predicted_rul"] < 75
            else "Healthy"
        ),
        "num_cycles": int(len(demo_grp)),
        "sensor_history": demo_grp[INDEX_COLS + SETTING_COLS + active_sensors]
            .to_dict(orient="records"),
        "predicted_rul_curve": [round(float(p), 2) for p in demo_preds],
    }

    demo_path = os.path.join(DATA_DIR, "demo_unit.json")
    with open(demo_path, "w") as f:
        json.dump(demo_unit_data, f, indent=2)
    print(f"  ✓ data/demo_unit.json")

    # ── Plot degradation curve ───────────────────────────────────────────
    cycles = demo_grp["time_in_cycles"].values
    # Compute "actual" RUL curve from ground truth at last cycle
    max_test_cycle = cycles.max()
    actual_rul_curve = true_rul_at_end + (max_test_cycle - cycles)
    actual_rul_curve = np.clip(actual_rul_curve, 0, RUL_CAP)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(cycles, actual_rul_curve, "o-", color="#2563eb", markersize=3,
            linewidth=2, label="Actual RUL", alpha=0.8)
    ax.plot(cycles, demo_preds, "s-", color="#dc2626", markersize=3,
            linewidth=2, label="Predicted RUL", alpha=0.8)
    ax.axhline(y=25, color="#f59e0b", linestyle="--", linewidth=1.5,
               label="Critical Threshold (25 cycles)")
    ax.fill_between(cycles, 0, 25, color="#fef3c7", alpha=0.4)
    ax.set_xlabel("Operating Cycle", fontsize=12)
    ax.set_ylabel("Remaining Useful Life (cycles)", fontsize=12)
    ax.set_title(
        f"RUL Degradation — Unit {demo_unit_id}  "
        f"(Pred: {best['predicted_rul']:.1f} | True: {true_rul_at_end})",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_path = os.path.join(OUTPUT_DIR, "rul_degradation_plot.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ outputs/rul_degradation_plot.png")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print(f"  Validation RMSE : {val_rmse:.2f} cycles")
    print(f"  Demo Unit       : {demo_unit_id}")
    print(f"  Predicted RUL   : {best['predicted_rul']:.1f} cycles")
    print(f"  True RUL        : {true_rul_at_end} cycles")
    print(f"  Health Status   : {demo_unit_data['engine_health_status']}")
    print("=" * 60)

    return val_rmse, demo_unit_data


if __name__ == "__main__":
    main()
