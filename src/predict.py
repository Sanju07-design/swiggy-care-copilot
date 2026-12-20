"""Refund-risk prediction functions using the saved v2 model."""

from pathlib import Path
from collections.abc import Mapping
from typing import Any, Optional

import joblib
import pickle
from functools import lru_cache
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "refund_risk_v2.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "orders_features.csv"


def load_model_bundle():
    """Load the trained model and its metadata."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run python -m src.train first."
        )

    bundle = joblib.load(MODEL_PATH)

    required_keys = ["model", "feature_columns", "threshold"]
    missing_keys = [
        key for key in required_keys if key not in bundle
    ]

    if missing_keys:
        raise ValueError(
            f"Model file is missing required information: {missing_keys}"
        )

    return bundle



@lru_cache(maxsize=2)
def load_model(version="v2"):
    """Load a versioned refund-risk model bundle from its pickle artifact."""
    if version not in {"v1", "v2"}:
        raise ValueError("version must be 'v1' or 'v2'.")

    model_path = PROJECT_ROOT / "models" / f"model_{version}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run python -m src.train first."
        )

    with open(model_path, "rb") as file:
        bundle = pickle.load(file)

    required = {"model", "feature_columns", "threshold"}
    missing = required - set(bundle)
    if missing:
        raise ValueError(f"Model bundle is missing keys: {sorted(missing)}")

    return bundle


def predict_one(order_dict, version="v2"):
    """
    Predict refund risk for one order.

    Accepts either:
      1. A cleaned order row from orders_clean.csv.
      2. An already engineered row from orders_features.csv.

    For cleaned orders, feature engineering is performed here.
    """
    if not isinstance(order_dict, Mapping):
        raise TypeError("order_dict must be a dictionary.")

    bundle = load_model(version)
    feature_columns = bundle["feature_columns"]

    # Existing model-ready input: use its engineered features directly.
    if all(column in order_dict for column in feature_columns):
        frame = prepare_features(order_dict, feature_columns)

    else:
        # Cleaned-order input: create the engineered features first.
        from src.features import build_features

        raw_record = dict(order_dict)

        # The target is not a prediction input. The feature builder retains
        # it for data-processing consistency, so use a harmless placeholder.
        raw_record["refund_requested"] = 0

        engineered = build_features(pd.DataFrame([raw_record]))

        # Validate categorical values against the model's training vocabulary.
        categorical_prefixes = (
            "city_tier",
            "cuisine_category",
            "payment_mode",
            "weather",
        )

        for prefix in categorical_prefixes:
            allowed_values = {
                column[len(prefix) + 1:]
                for column in feature_columns
                if column.startswith(prefix + "_")
            }
            supplied_value = str(raw_record[prefix])

            if supplied_value not in allowed_values:
                raise ValueError(
                    f"Unknown {prefix} value: {supplied_value}"
                )

        # A one-row get_dummies call only creates columns for categories
        # present in that row. Add absent trained categories as zero.
        one_hot_prefixes = tuple(
            prefix + "_"
            for prefix in categorical_prefixes
        )

        for column in feature_columns:
            if column not in engineered.columns:
                if column.startswith(one_hot_prefixes):
                    engineered[column] = 0
                else:
                    raise ValueError(
                        f"Feature engineering did not create: {column}"
                    )

        frame = prepare_features(
            engineered.iloc[0].to_dict(),
            feature_columns,
        )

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

    if order_dict.get("order_id") is not None:
        result["order_id"] = str(order_dict["order_id"])

    return result


def predict_batch(input_csv, output_csv, version="v2"):
    """Predict refund risk for every row in an engineered-feature CSV."""
    input_path = Path(input_csv)
    output_path = Path(output_csv)

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    orders = pd.read_csv(input_path)
    if orders.empty:
        raise ValueError("Input CSV contains no orders.")

    predictions = []
    for _, row in orders.iterrows():
        predictions.append(predict_one(row.to_dict(), version=version))

    results = pd.DataFrame(predictions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results


# The default production/demo threshold is read from the saved v2 bundle.
RISK_THRESHOLD = float(load_model("v2")["threshold"])


def prepare_features(features: Mapping[str, Any], feature_columns):
    """Validate and arrange input features in the expected model order."""
    if not isinstance(features, Mapping):
        raise TypeError("Features must be supplied as a dictionary.")

    missing = [
        column for column in feature_columns if column not in features
    ]

    if missing:
        raise ValueError(
            "Missing required feature values: " + ", ".join(missing)
        )

    # Ignore additional fields such as order_id and refund_requested.
    row = {
        column: features[column]
        for column in feature_columns
    }

    frame = pd.DataFrame([row], columns=feature_columns)

    for column in feature_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    if frame.isnull().any().any():
        invalid = frame.columns[frame.isnull().any()].tolist()
        raise ValueError(
            "Missing or non-numeric values for: " + ", ".join(invalid)
        )

    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Feature values must be finite numbers.")

    return frame


def predict_risk_from_features(
    features: Mapping[str, Any],
    order_id: Optional[str] = None,
):
    """
    Predict refund risk from a complete set of engineered feature values.

    The target column is never used as an input.
    """
    bundle = load_model_bundle()

    feature_columns = bundle["feature_columns"]
    model = bundle["model"]
    threshold = float(bundle["threshold"])

    frame = prepare_features(features, feature_columns)

    probability = float(model.predict_proba(frame)[0, 1])
    high_risk = probability >= threshold

    result = {
        "refund_risk_probability": round(probability, 6),
        "risk_level": "HIGH" if high_risk else "NORMAL",
        "high_risk": bool(high_risk),
        "decision_threshold": threshold,
        "model_version": bundle.get("version", "unknown"),
        "model_name": bundle.get(
            "selected_model_name",
            "Refund Risk Model",
        ),
    }

    if order_id is not None:
        result["order_id"] = str(order_id)

    return result


def predict_order_risk(order_id: str):
    """
    Look up an order in the processed dataset and predict its refund risk.

    Raises:
        ValueError: If the order ID is empty.
        FileNotFoundError: If the processed order dataset is missing.
        KeyError: If the order ID is not found.
    """
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("A non-empty order ID must be provided.")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Order dataset not found at {DATA_PATH}. "
            "Run the data preparation pipeline first."
        )

    orders = pd.read_csv(DATA_PATH)

    if "order_id" not in orders.columns:
        raise ValueError("The dataset does not contain an order_id column.")

    matches = orders.loc[
        orders["order_id"].astype(str) == order_id.strip()
    ]

    if matches.empty:
        raise KeyError(f"Order ID '{order_id}' was not found.")

    if len(matches) > 1:
        raise ValueError(
            f"Order ID '{order_id}' appears more than once."
        )

    record = matches.iloc[0].to_dict()

    result = predict_risk_from_features(
        features=record,
        order_id=order_id.strip(),
    )

    return result


if __name__ == "__main__":
    print("========== REFUND-RISK PREDICTION TEST ==========")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Run the data preparation pipeline before testing predictions."
        )

    sample_orders = pd.read_csv(DATA_PATH)

    sample_order_id = str(sample_orders.iloc[0]["order_id"])

    print("\nSample order ID:", sample_order_id)
    print("\nPrediction:")
    print(predict_order_risk(sample_order_id))
