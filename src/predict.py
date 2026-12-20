"""Versioned refund-risk inference for cleaned, engineered and batch orders."""

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
import pickle
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_ORDERS_PATH = PROJECT_ROOT / "data" / "processed" / "orders_clean.csv"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "orders_features.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "refund_risk_v2.joblib"
SEGMENT_MAP_PATH = PROJECT_ROOT / "data" / "processed" / "customer_segments.csv"


@lru_cache(maxsize=2)
def load_model(version="v2"):
    """Load v1 or v2 model bundle with a compatibility fallback to joblib."""
    if version not in {"v1", "v2"}:
        raise ValueError("version must be 'v1' or 'v2'.")
    path = PROJECT_ROOT / "models" / f"model_{version}.pkl"
    if path.exists():
        with path.open("rb") as file:
            bundle = pickle.load(file)
    else:
        fallback = PROJECT_ROOT / "models" / f"refund_risk_{version}.joblib"
        if not fallback.exists():
            raise FileNotFoundError(f"Model file not found: {path} or {fallback}")
        bundle = joblib.load(fallback)
    required = {"model", "feature_columns", "threshold"}
    missing = required - set(bundle)
    if missing:
        raise ValueError(f"Model bundle is missing keys: {sorted(missing)}")
    return bundle


def load_model_bundle():
    """Backward-compatible alias for the v2 model bundle."""
    return load_model("v2")


@lru_cache(maxsize=1)
def _load_segment_map():
    if not SEGMENT_MAP_PATH.exists():
        return {}
    mapping = pd.read_csv(SEGMENT_MAP_PATH)
    if not {"customer_id", "segment"}.issubset(mapping.columns):
        raise ValueError("customer_segments.csv must contain customer_id and segment.")
    return dict(zip(mapping["customer_id"].astype(str), mapping["segment"].astype(int)))


def prepare_features(features: Mapping[str, Any], feature_columns):
    """Validate and arrange model features in the exact training column order."""
    if not isinstance(features, Mapping):
        raise TypeError("Features must be supplied as a dictionary.")
    missing = [column for column in feature_columns if column not in features]
    if missing:
        raise ValueError("Missing required feature values: " + ", ".join(missing))
    row = {column: features[column] for column in feature_columns}
    frame = pd.DataFrame([row], columns=feature_columns)
    for column in feature_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.isnull().any().any():
        invalid = frame.columns[frame.isnull().any()].tolist()
        raise ValueError("Missing or non-numeric values for: " + ", ".join(invalid))
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Feature values must be finite numbers.")
    return frame


def _add_segment_features(record, feature_columns):
    """Look up a customer's saved cluster and create trained segment dummy columns."""
    segment_columns = [c for c in feature_columns if c.startswith("segment_")]
    if not segment_columns:
        return record
    customer_id = str(record.get("customer_id", "")).strip()
    segment = record.get("segment")
    if segment is None:
        segment = _load_segment_map().get(customer_id)
    if segment is None:
        raise ValueError(
            f"No saved customer segment found for customer_id={customer_id!r}. "
            "Run python -m src.segments before prediction."
        )
    segment = int(segment)
    for column in segment_columns:
        suffix = column[len("segment_"):]
        record[column] = int(suffix == str(segment))
    return record


def predict_one(order_dict, version="v2"):
    """Predict one cleaned order or engineered modelling row; target is never used."""
    if not isinstance(order_dict, Mapping):
        raise TypeError("order_dict must be a dictionary.")
    bundle = load_model(version)
    feature_columns = bundle["feature_columns"]
    record = dict(order_dict)
    record.pop("refund_requested", None)

    # Cleaned orders are transformed through the Part A feature builder.
    cleaned_fields = {
        "order_date", "city_tier", "cuisine_category", "membership_level",
        "payment_mode", "weather", "items_count", "order_value_inr",
        "delivery_distance_km", "promised_eta_min", "actual_delivery_min",
    }
    if cleaned_fields.issubset(record):
        from src.features import build_features
        source = dict(record)
        source["refund_requested"] = 0  # placeholder is excluded from predictors
        engineered = build_features(pd.DataFrame([source]))
        record.update(engineered.iloc[0].to_dict())

        # A one-row DataFrame only creates dummy columns for categories present
        # in that row. Restore the full training schema with zeros for absent
        # nominal-category columns before arranging the model feature matrix.
        dummy_prefixes = (
            "city_tier_",
            "cuisine_category_",
            "payment_mode_",
            "weather_",
        )
        for column in feature_columns:
            if column not in record and column.startswith(dummy_prefixes):
                record[column] = 0

    record = _add_segment_features(record, feature_columns)
    frame = prepare_features(record, feature_columns)
    probability = float(bundle["model"].predict_proba(frame)[0, 1])
    threshold = float(bundle["threshold"])
    result = {
        "refund_risk_probability": round(probability, 6),
        "risk_level": "HIGH" if probability >= threshold else "NORMAL",
        "high_risk": bool(probability >= threshold),
        "decision_threshold": threshold,
        "model_version": bundle.get("version", version),
        "model_name": bundle.get("selected_model_name", "Refund Risk Model"),
    }
    if record.get("order_id") is not None:
        result["order_id"] = str(record["order_id"])
    return result


def predict_batch(input_csv, output_csv, version="v2"):
    """Predict a CSV of cleaned orders (or engineered rows), save flags and return results."""
    input_path, output_path = Path(input_csv), Path(output_csv)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    orders = pd.read_csv(input_path)
    if orders.empty:
        raise ValueError("Input CSV contains no orders.")
    predictions = [
        predict_one(row, version=version)
        for row in orders.to_dict(orient="records")
    ]
    results = pd.DataFrame(predictions)

    # Verify the first 20 in-memory batch probabilities against independent
    # single-record calls before writing the output CSV, as required.
    reference = np.asarray([
        predict_one(row, version=version)["refund_risk_probability"]
        for row in orders.head(20).to_dict(orient="records")
    ], dtype=float)
    batch_values = results.head(20)["refund_risk_probability"].to_numpy(dtype=float)
    if not np.allclose(reference, batch_values, atol=1e-9, rtol=0):
        raise AssertionError("Batch and single-order probabilities differ by more than 1e-9.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results


def predict_risk_from_features(features: Mapping[str, Any], order_id: Optional[str] = None):
    """Predict from a complete already-engineered feature mapping."""
    record = dict(features)
    if order_id is not None:
        record["order_id"] = order_id
    return predict_one(record, version="v2")


def predict_order_risk(order_id: str):
    """Look up a cleaned order by ID and predict its refund-request risk."""
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("A non-empty order ID must be provided.")
    source_path = CLEAN_ORDERS_PATH if CLEAN_ORDERS_PATH.exists() else FEATURES_PATH
    if not source_path.exists():
        raise FileNotFoundError(
            "Cleaned orders are missing. Run python -m src.data and python -m src.features."
        )
    orders = pd.read_csv(source_path)
    matches = orders.loc[orders["order_id"].astype(str) == order_id.strip()]
    if matches.empty:
        raise KeyError(f"Order ID '{order_id}' was not found.")
    if len(matches) > 1:
        raise ValueError(f"Order ID '{order_id}' appears more than once.")
    return predict_one(matches.iloc[0].to_dict(), version="v2")


RISK_THRESHOLD = float(load_model("v2")["threshold"])


if __name__ == "__main__":
    print("RISK_THRESHOLD:", RISK_THRESHOLD)
    sample = pd.read_csv(CLEAN_ORDERS_PATH)
    print(predict_one(sample.iloc[0].to_dict(), version="v2"))
