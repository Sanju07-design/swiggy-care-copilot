"""Customer-level K-Means segmentation and order-level modelling join."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "orders_features.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"


def build_customer_segments(orders):
    """Fit K-Means on one row per customer and return all assignment artefacts."""
    required = {
        "customer_id", "order_id", "orders_last_90d",
        "avg_order_value_inr", "customer_tenure_days", "refund_requested",
    }
    missing = required - set(orders.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    customers = (
        orders.groupby("customer_id", as_index=False)
        .agg(
            orders_last_90d=("orders_last_90d", "max"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            customer_tenure_days=("customer_tenure_days", "max"),
        )
    )
    feature_columns = [
        "orders_last_90d", "avg_order_value_inr", "customer_tenure_days"
    ]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers[feature_columns])

    rows, candidates = [], {}
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(scaled)
        score = float(silhouette_score(scaled, labels))
        rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette_score": score,
        })
        candidates[k] = model

    metrics = pd.DataFrame(rows)
    # Highest silhouette is the selection rule; inertia is the complementary
    # compactness/elbow diagnostic and is reported for every tested K.
    best_k = int(metrics.loc[metrics["silhouette_score"].idxmax(), "k"])
    model = candidates[best_k]
    customers["segment"] = model.predict(scaled).astype(int)

    mapping = customers[["customer_id", "segment"]].copy()
    order_segment = orders.merge(
        mapping, on="customer_id", how="left", validate="many_to_one"
    )
    if order_segment["segment"].isna().any():
        raise AssertionError("Some orders did not receive a customer segment.")

    order_refund = (
        order_segment.groupby("segment", as_index=False)
        .agg(order_level_refund_rate=("refund_requested", "mean"))
    )
    profiles = (
        customers.groupby("segment", as_index=False)
        .agg(
            customer_count=("customer_id", "nunique"),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
            mean_customer_tenure_days=("customer_tenure_days", "mean"),
            median_orders_last_90d=("orders_last_90d", "median"),
            median_avg_order_value_inr=("avg_order_value_inr", "median"),
            median_customer_tenure_days=("customer_tenure_days", "median"),
        )
        .merge(order_refund, on="segment", how="left")
    )

    overall = customers[feature_columns].median()

    def business_name(row):
        frequency = (
            "Frequent" if row["median_orders_last_90d"] >= overall["orders_last_90d"]
            else "Occasional"
        )
        spending = (
            "High basket" if row["median_avg_order_value_inr"] >= overall["avg_order_value_inr"]
            else "Value basket"
        )
        tenure = (
            "Established" if row["median_customer_tenure_days"] >= overall["customer_tenure_days"]
            else "Newer"
        )
        return f"{frequency} / {spending} / {tenure}"

    profiles["segment_name"] = profiles.apply(business_name, axis=1)
    mapping = mapping.merge(
        profiles[["segment", "segment_name"]], on="segment", how="left"
    )

    model_table = order_segment.drop(columns=["segment"]).copy()
    model_table["segment"] = order_segment["segment"].astype(int)
    model_table = pd.get_dummies(
        model_table, columns=["segment"], prefix="segment", dtype="int8"
    )
    return (
        customers, mapping, profiles, metrics, model_table,
        scaler, model, best_k, feature_columns,
    )


def main():
    for folder in (OUTPUT_DIR, MODEL_DIR, DOCS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run data preparation and feature engineering first."
        )

    orders = pd.read_csv(DATA_PATH)
    (
        customers, mapping, profiles, metrics, model_table,
        scaler, model, best_k, feature_columns,
    ) = build_customer_segments(orders)

    metrics.to_csv(OUTPUT_DIR / "segment_metrics.csv", index=False)
    mapping[["customer_id", "segment"]].to_csv(
        OUTPUT_DIR / "customer_segments.csv", index=False
    )
    profiles.to_csv(OUTPUT_DIR / "segment_profiles.csv", index=False)
    model_table.to_csv(OUTPUT_DIR / "orders_model.csv", index=False)

    segmenter = {
        "scaler": scaler,
        "model": model,
        "feature_columns": feature_columns,
        "best_k": best_k,
        "random_state": 42,
    }
    joblib.dump(segmenter, MODEL_DIR / "segmenter.pkl")
    joblib.dump(segmenter, MODEL_DIR / "customer_segmentation.joblib")

    lines = [
        "# Customer Segmentation Report", "",
        "## Method", "",
        "One row per customer was formed from the engineered order table. The three "
        "clustering variables were standardised with StandardScaler; K-Means was "
        "evaluated for K=2..6 using random_state=42 and n_init=20.", "",
        "| K | Inertia | Silhouette score |", "|---:|---:|---:|",
    ]
    for row in metrics.to_dict("records"):
        lines.append(
            f"| {row['k']} | {row['inertia']:.3f} | {row['silhouette_score']:.4f} |"
        )
    lines += [
        "", f"Selected K={best_k}: the highest silhouette score was used to balance "
        "cluster separation, while inertia was reviewed for diminishing returns. "
        "The choice does not minimise inertia alone.", "",
        "## Segment profiles", "",
        "| Segment | Business name | Customers | Mean orders/90d | Mean AOV (INR) | Mean tenure (days) | Order refund rate |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in profiles.to_dict("records"):
        lines.append(
            f"| {row['segment']} | {row['segment_name']} | {row['customer_count']} | "
            f"{row['mean_orders_last_90d']:.2f} | {row['mean_avg_order_value_inr']:.2f} | "
            f"{row['mean_customer_tenure_days']:.2f} | {row['order_level_refund_rate']:.4%} |"
        )
    lines += [
        "", "## Integration", "",
        "- data/processed/customer_segments.csv contains the customer-to-segment mapping.",
        "- data/processed/orders_model.csv joins segments to orders and includes one-hot segment_* columns.",
        "- models/segmenter.pkl stores the fitted scaler, K-Means model and feature names.",
        "- Customer clustering and its profile statistics use all rows by assignment design; this is a known transductive simplification.",
    ]
    (DOCS_DIR / "segmentation_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        "Customer rows:", len(customers),
        "| order rows:", len(model_table),
        "| selected K:", best_k,
    )
    print(
        "Saved orders_model.csv, customer_segments.csv, segment_profiles.csv, "
        "segment_metrics.csv and segmenter.pkl"
    )


if __name__ == "__main__":
    main()
