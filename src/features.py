
"""Part A: reusable feature engineering for order records."""

from pathlib import Path

import numpy as np
import pandas as pd


PROCESSED_DIR = Path("data/processed")

# Manually defined distance bands.
DISTANCE_BINS = [
    0.0,
    2.0,
    4.0,
    6.0,
    8.0,
    10.0,
    12.0,
    14.000001,
]

DISTANCE_LABELS = [
    "0-2 km",
    "2-4 km",
    "4-6 km",
    "6-8 km",
    "8-10 km",
    "10-12 km",
    "12-14 km",
]

# Business hierarchy for membership.
MEMBERSHIP_MAPPING = {
    "Basic": 0,
    "Silver": 1,
    "Gold": 2,
}

# Nominal columns to one-hot encode.
NOMINAL_COLUMNS = [
    "city_tier",
    "cuisine_category",
    "payment_mode",
    "weather",
]


def build_features(df):
    """
    Generate model-ready order features from cleaned orders.

    Features include:
        - order_month
        - order_dayofweek
        - is_weekend
        - delay_min
        - delay_ratio
        - value_per_item
        - distance_band
        - membership_level_code
        - one-hot encoded nominal columns

    Original order_id, customer_id and refund_requested are retained.

    Numerical scaling is intentionally not performed here.
    """

    features = df.copy()

    required_columns = [
        "order_id",
        "customer_id",
        "order_date",
        "city_tier",
        "cuisine_category",
        "membership_level",
        "payment_mode",
        "weather",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "refund_requested",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            "Required columns are missing: {}".format(
                missing_columns
            )
        )

    # ---------------------------------------------------------
    # 1. Date-time features
    # ---------------------------------------------------------

    features["order_date"] = pd.to_datetime(
        features["order_date"],
        errors="raise",
    )

    features["order_month"] = features["order_date"].dt.month

    # Monday = 0, Sunday = 6.
    features["order_dayofweek"] = (
        features["order_date"].dt.dayofweek
    )

    # Boolean weekend indicator.
    features["is_weekend"] = (
        features["order_dayofweek"] >= 5
    )

    # ---------------------------------------------------------
    # 2. Derived numerical features
    # ---------------------------------------------------------

    features["delay_min"] = (
        features["actual_delivery_min"]
        - features["promised_eta_min"]
    )

    if (features["promised_eta_min"] <= 0).any():
        raise ValueError(
            "promised_eta_min must be greater than zero."
        )

    if (features["items_count"] <= 0).any():
        raise ValueError(
            "items_count must be greater than zero."
        )

    features["delay_ratio"] = (
        features["delay_min"]
        / features["promised_eta_min"]
    )

    features["value_per_item"] = (
        features["order_value_inr"]
        / features["items_count"]
    )

    # ---------------------------------------------------------
    # 3. Delivery distance bands
    # ---------------------------------------------------------

    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
        right=True,
    )

    if features["distance_band"].isna().any():
        invalid_distances = features.loc[
            features["distance_band"].isna(),
            "delivery_distance_km",
        ]

        raise ValueError(
            "Some delivery distances do not fit the defined bands: "
            "{}".format(invalid_distances.tolist())
        )

    # ---------------------------------------------------------
    # 4. Membership ordinal encoding
    # ---------------------------------------------------------

    features["membership_level_code"] = (
        features["membership_level"].map(MEMBERSHIP_MAPPING)
    )

    if features["membership_level_code"].isna().any():
        unknown_levels = (
            features.loc[
                features["membership_level_code"].isna(),
                "membership_level",
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Unknown membership levels: {}".format(unknown_levels)
        )

    features["membership_level_code"] = (
        features["membership_level_code"].astype(int)
    )

    # ---------------------------------------------------------
    # 5. One-hot encode nominal columns
    # ---------------------------------------------------------

    features = pd.get_dummies(
        features,
        columns=NOMINAL_COLUMNS,
        prefix=NOMINAL_COLUMNS,
        dtype=np.int8,
    )

    # ---------------------------------------------------------
    # 6. Validate retained identifiers and target
    # ---------------------------------------------------------

    retained_columns = [
        "order_id",
        "customer_id",
        "refund_requested",
    ]

    for column in retained_columns:
        if column not in features.columns:
            raise AssertionError(
                "Required column was lost: {}".format(column)
            )

    if len(features) != len(df):
        raise AssertionError(
            "Feature engineering changed the row count."
        )

    if features.isna().any().any():
        missing = features.isna().sum()
        missing = missing[missing > 0]

        raise ValueError(
            "Missing values found in feature table: {}".format(
                missing.to_dict()
            )
        )

    return features


def main():
    """Build and save the processed order feature table."""

    input_path = PROCESSED_DIR / "orders_clean.csv"
    output_path = PROCESSED_DIR / "orders_features.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            "{} was not found. Run python -m src.data first.".format(
                input_path
            )
        )

    clean_orders = pd.read_csv(input_path)

    features = build_features(clean_orders)

    features.to_csv(
        output_path,
        index=False,
    )

    print("Cleaned orders shape:", clean_orders.shape)
    print("Feature table shape:", features.shape)

    print(
        "Feature table missing values:",
        int(features.isna().sum().sum()),
    )

    print("\nDistance band counts:")
    print(
        features["distance_band"]
        .value_counts()
        .sort_index()
    )

    print("\nMembership encoding:")
    print(MEMBERSHIP_MAPPING)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
