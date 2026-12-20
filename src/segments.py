"""Customer segmentation using K-Means clustering."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# Project paths
DATA_PATH = Path("data/processed/orders_features.csv")
OUTPUT_DIR = Path("data/processed")
MODEL_DIR = Path("models")
DOCS_DIR = Path("docs")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load the engineered order-level data
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"{DATA_PATH} not found. Run python -m src.data "
        "and python -m src.features first."
    )

orders = pd.read_csv(DATA_PATH)

required_columns = [
    "customer_id",
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]

missing_columns = [
    column for column in required_columns if column not in orders.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

print("Loaded orders:", orders.shape)


# 2. Create one row per customer
# These are customer-level variables, not order-level observations.
customers = (
    orders.groupby("customer_id", as_index=False)
    .agg(
        orders_last_90d=("orders_last_90d", "max"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "max"),
        total_orders=("order_id", "count"),
    )
)

feature_columns = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]

if customers[feature_columns].isnull().any().any():
    raise ValueError("Missing values found in customer segmentation features.")

print("Unique customers:", len(customers))
print("Customer profile shape:", customers.shape)


# 3. Scale the three clustering variables
scaler = StandardScaler()
X_scaled = scaler.fit_transform(customers[feature_columns])


# 4. Evaluate K-Means for K = 2 through K = 6
results = []
trained_models = {}

for k in range(2, 7):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20,
    )

    cluster_labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, cluster_labels)

    results.append(
        {
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": score,
        }
    )

    trained_models[k] = model

    print(
        f"K={k} | "
        f"Inertia={model.inertia_:.2f} | "
        f"Silhouette={score:.4f}"
    )


# 5. Select the model with the highest silhouette score
metrics = pd.DataFrame(results)
metrics.to_csv(OUTPUT_DIR / "segment_metrics.csv", index=False)

best_k = int(
    metrics.loc[metrics["silhouette_score"].idxmax(), "k"]
)

best_model = trained_models[best_k]

print(f"\nSelected K: {best_k}")


# 6. Assign customer segments
customers["cluster"] = best_model.predict(X_scaled)


# 7. Build customer segment profiles
profiles = (
    customers.groupby("cluster")
    .agg(
        customer_count=("customer_id", "count"),
        median_orders_last_90d=("orders_last_90d", "median"),
        median_avg_order_value_inr=("avg_order_value_inr", "median"),
        median_customer_tenure_days=("customer_tenure_days", "median"),
        mean_orders_last_90d=("orders_last_90d", "mean"),
        mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
        mean_customer_tenure_days=("customer_tenure_days", "mean"),
    )
    .reset_index()
)

# Add interpretable business labels using overall customer medians.
overall_medians = customers[feature_columns].median()


def describe_segment(row):
    frequency = (
        "High frequency"
        if row["median_orders_last_90d"] >= overall_medians["orders_last_90d"]
        else "Low frequency"
    )

    spending = (
        "High spend"
        if row["median_avg_order_value_inr"] >= overall_medians["avg_order_value_inr"]
        else "Low spend"
    )

    tenure = (
        "Established"
        if row["median_customer_tenure_days"] >= overall_medians["customer_tenure_days"]
        else "Newer"
    )

    return f"{frequency} | {spending} | {tenure}"


profiles["segment_label"] = profiles.apply(describe_segment, axis=1)

customers = customers.merge(
    profiles[["cluster", "segment_label"]],
    on="cluster",
    how="left",
)


# 8. Save outputs
customers.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)
profiles.to_csv(OUTPUT_DIR / "segment_profiles.csv", index=False)

joblib.dump(
    {
        "scaler": scaler,
        "model": best_model,
        "feature_columns": feature_columns,
        "best_k": best_k,
    },
    MODEL_DIR / "customer_segmentation.joblib",
)


# 9. Create a segmentation report
report_lines = [
    "# Customer Segmentation Report",
    "",
    "## Method",
    "",
    "K-Means clustering was applied to customer-level data.",
    "One row per customer was created before clustering.",
    "",
    "The three clustering variables were:",
    "- Orders in the last 90 days",
    "- Average order value (INR)",
    "- Customer tenure (days)",
    "",
    "The variables were standardised using StandardScaler.",
    "K values from 2 through 6 were evaluated using inertia and silhouette score.",
    "",
    f"## Selected model: K={best_k}",
    "",
    "## Model evaluation",
    "",
    "| K | Inertia | Silhouette score |",
    "|---:|---:|---:|",
]

for row in results:
    report_lines.append(
        f"| {row['k']} | {row['inertia']:.2f} | "
        f"{row['silhouette_score']:.4f} |"
    )

report_lines.extend(
    [
        "",
        "## Segment profiles",
        "",
        "| Cluster | Customers | Median orders (90d) | "
        "Median average order value (INR) | Median tenure (days) | Segment label |",
        "|---:|---:|---:|---:|---:|---|",
    ]
)

for _, row in profiles.iterrows():
    report_lines.append(
        f"| {int(row['cluster'])} | {int(row['customer_count'])} | "
        f"{row['median_orders_last_90d']:.1f} | "
        f"{row['median_avg_order_value_inr']:.2f} | "
        f"{row['median_customer_tenure_days']:.1f} | "
        f"{row['segment_label']} |"
    )

report_lines.extend(
    [
        "",
        "## Output files",
        "",
        "- `data/processed/segment_metrics.csv`",
        "- `data/processed/customer_segments.csv`",
        "- `data/processed/segment_profiles.csv`",
        "- `models/customer_segmentation.joblib`",
    ]
)

(DOCS_DIR / "segmentation_report.md").write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)


# 10. Print final results
print("\nSEGMENT PROFILES")
print(profiles.to_string(index=False))

print("\nSaved:")
print("- data/processed/segment_metrics.csv")
print("- data/processed/customer_segments.csv")
print("- data/processed/segment_profiles.csv")
print("- models/customer_segmentation.joblib")
print("- docs/segmentation_report.md")
