
"""Part A: data loading, audit, cleaning and exploratory analysis."""

from pathlib import Path
import platform

import numpy as np
import pandas as pd


RAW_ORDERS = Path("data/raw/orders.csv")
RAW_TICKETS = Path("data/raw/tickets.csv")
PROCESSED_DIR = Path("data/processed")
DOCS_DIR = Path("docs")

OUTLIER_COLUMNS = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating",
]


def read_orders(path):
    """Read orders from a CSV file and return a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read tickets from a CSV file and return a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """
    Audit an orders DataFrame.

    Returns:
        A dictionary containing shape, data types, missing-value counts,
        fully duplicated row count and numeric descriptive statistics.
    """
    numeric_columns = df.select_dtypes(include=[np.number]).columns

    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": df[numeric_columns].describe(),
    }


def clean_orders(df):
    """
    Clean the raw orders DataFrame.

    Operations:
        1. Remove exact duplicate rows.
        2. Parse order_date using the explicit DD-MM-YYYY format.
        3. Impute missing restaurant ratings with the median.
        4. Impute missing customer ages with the median.
        5. Flag order-value outliers using the 1.5 x IQR rule.

    Outliers are flagged and retained, not deleted.
    """
    clean = df.drop_duplicates(keep="first").copy()
    clean.reset_index(drop=True, inplace=True)

    # Convert the date using the exact format in the source dataset.
    clean["order_date"] = pd.to_datetime(
        clean["order_date"],
        format="%d-%m-%Y",
        errors="raise",
    )

    # Median imputation for missing restaurant ratings.
    rating_median = clean["restaurant_rating"].median()
    clean["restaurant_rating"] = clean["restaurant_rating"].fillna(
        rating_median
    )

    # Median imputation for missing customer ages.
    age_median = clean["customer_age"].median()
    clean["customer_age"] = clean["customer_age"].fillna(age_median)

    # Calculate IQR fences for order value.
    q1 = clean["order_value_inr"].quantile(0.25)
    q3 = clean["order_value_inr"].quantile(0.75)
    iqr = q3 - q1

    lower_fence = q1 - (1.5 * iqr)
    upper_fence = q3 + (1.5 * iqr)

    # Flag outliers without removing them.
    clean["is_high_value_order"] = (
        (clean["order_value_inr"] < lower_fence)
        | (clean["order_value_inr"] > upper_fence)
    ).astype(bool)

    # Validate the cleaned dataset.
    missing_values = int(clean.isna().sum().sum())

    if missing_values > 0:
        missing_details = clean.isna().sum()
        missing_details = missing_details[missing_details > 0]

        raise ValueError(
            "Missing values remain after cleaning: {}".format(
                missing_details.to_dict()
            )
        )

    if clean["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs remain after cleaning.")

    if len(clean) != 4000:
        raise ValueError(
            "Expected 4000 cleaned orders, found {}.".format(len(clean))
        )

    return clean


def markdown_table(headers, rows):
    """Convert headers and rows into a Markdown table."""
    lines = []

    lines.append("| " + " | ".join(str(x) for x in headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")

    for row in rows:
        formatted = []

        for value in row:
            if pd.isna(value):
                value = "—"
            elif isinstance(value, (float, np.floating)):
                value = "{:.4f}".format(float(value))
            elif isinstance(value, (int, np.integer)):
                value = str(int(value))

            value = str(value).replace("|", "\\|").replace("\n", " ")
            formatted.append(value)

        lines.append("| " + " | ".join(formatted) + " |")

    return "\n".join(lines)


def write_audit_report(raw_orders, clean_orders_df):
    """Generate docs/data_audit.md from the actual datasets."""
    audit = audit_orders(raw_orders)

    # Data types.
    dtype_rows = [
        [column, str(dtype)]
        for column, dtype in audit["dtypes"].items()
    ]

    # Missing values.
    missing_rows = [
        [column, int(count)]
        for column, count in audit["missing"].items()
    ]

    # Numeric statistics.
    describe = audit["numeric_describe"].round(4)

    describe_headers = ["Statistic"] + [
        str(column) for column in describe.columns
    ]

    describe_rows = []

    for statistic, values in describe.iterrows():
        describe_rows.append(
            [statistic] + values.tolist()
        )

    # Actual imputation values.
    rating_median = clean_orders_df["restaurant_rating"].median()
    age_median = clean_orders_df["customer_age"].median()

    # Actual IQR fences and flagged observations.
    q1 = clean_orders_df["order_value_inr"].quantile(0.25)
    q3 = clean_orders_df["order_value_inr"].quantile(0.75)
    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    high_value_count = int(
        clean_orders_df["is_high_value_order"].sum()
    )

    distance_edges = [
        0, 2, 4, 6, 8, 10, 12, 14.000001
    ]

    report = [
        "# Part A — Data Audit and Cleaning Report",
        "",
        "## Environment versions",
        "",
        "- Python: {}".format(platform.python_version()),
        "- NumPy: {}".format(np.__version__),
        "- Pandas: {}".format(pd.__version__),
        "",
        "## Raw dataset overview",
        "",
        "- Raw dataset shape: {} rows and {} columns.".format(
            audit["shape"][0], audit["shape"][1]
        ),
        "- Fully duplicated rows: {}.".format(
            audit["duplicate_rows"]
        ),
        "- Cleaned dataset shape: {} rows and {} columns.".format(
            clean_orders_df.shape[0], clean_orders_df.shape[1]
        ),
        "- Total missing values after cleaning: {}.".format(
            int(clean_orders_df.isna().sum().sum())
        ),
        "- Duplicate order IDs after cleaning: {}.".format(
            int(clean_orders_df["order_id"].duplicated().sum())
        ),
        "",
        "## Column data types",
        "",
        markdown_table(
            ["Column", "Data type"],
            dtype_rows,
        ),
        "",
        "## Missing values in raw orders",
        "",
        markdown_table(
            ["Column", "Missing values"],
            missing_rows,
        ),
        "",
        "## Numeric descriptive statistics",
        "",
        markdown_table(
            describe_headers,
            describe_rows,
        ),
        "",
        "## Cleaning decisions",
        "",
        "### 1. Duplicate removal",
        "",
        "Exact duplicate rows were removed using "
        "`drop_duplicates(keep='first')`. "
        "This removes duplicate copies while preserving the original "
        "record for each order.",
        "",
        "### 2. Date conversion",
        "",
        "The order_date column was converted from text into a datetime "
        "column using the explicit `%d-%m-%Y` format.",
        "",
        "### 3. Restaurant rating imputation",
        "",
        "Missing restaurant ratings were replaced with the median value "
        "of {:.4f}. The median is less sensitive to extreme observations "
        "than the mean.".format(rating_median),
        "",
        "### 4. Customer age imputation",
        "",
        "Missing customer ages were replaced with the median value "
        "of {:.4f}. Median imputation provides a representative value "
        "without being strongly influenced by unusually high or low ages."
        .format(age_median),
        "",
        "### 5. High-value order outliers",
        "",
        "The order-value IQR lower fence is {:.4f} INR and the upper "
        "fence is {:.4f} INR. A total of {} orders were flagged using "
        "the 1.5 x IQR rule.".format(
            lower_fence, upper_fence, high_value_count
        ),
        "",
        "These orders were retained instead of being deleted. An unusually "
        "high order value may represent a legitimate business transaction, "
        "and deleting it would remove useful information from the dataset.",
        "",
        "### 6. Distance-band boundaries",
        "",
        "The manually selected distance-band edges are {} km. "
        "Every generated delivery distance must fall into one of "
        "the defined bands.".format(distance_edges),
        "",
        "### 7. Membership ordinal encoding",
        "",
        "Membership levels are encoded as Basic = 0, Silver = 1 and "
        "Gold = 2. This preserves the actual business hierarchy of "
        "membership levels.",
        "",
        "Alphabetical integer encoding would assign numbers based on "
        "the spelling of labels instead of their business importance. "
        "That could incorrectly represent the ordering of membership "
        "levels to a model.",
        "",
        "### 8. Feature scaling",
        "",
        "Scaling is not performed in the feature engineering function. "
        "The Part B modelling scaler will be fitted only on training "
        "data and then applied to test data, avoiding test-set "
        "information leakage during model fitting.",
        "",
        "### 9. Known simplification",
        "",
        "The cleaning medians and IQR fences are calculated using all "
        "available order rows. Customer segmentation is also performed "
        "on all customer rows by design, as specified in the assignment. "
        "This is a known simplification; predictive modelling scaling "
        "will still be restricted to the training split.",
        "",
    ]

    output_path = DOCS_DIR / "data_audit.md"
    output_path.write_text("\n".join(report), encoding="utf-8")


def write_eda_report(raw_orders):
    """Generate docs/eda_findings.md from actual raw orders."""

    # Five-number summaries and skewness.
    summary_rows = []
    skew_values = {}

    for column in OUTLIER_COLUMNS:
        values = raw_orders[column].dropna()

        summary_rows.append(
            [
                column,
                values.min(),
                values.quantile(0.25),
                values.median(),
                values.quantile(0.75),
                values.max(),
            ]
        )

        skew_values[column] = values.skew()

    most_skewed = max(
        skew_values,
        key=lambda column: abs(skew_values[column]),
    )

    strongest_skew = skew_values[most_skewed]

    if strongest_skew > 0:
        skew_reason = (
            "It has a longer right tail, suggesting a relatively small "
            "number of unusually high observations."
        )
    else:
        skew_reason = (
            "It has a longer left tail, suggesting a relatively small "
            "number of unusually low observations."
        )

    # IQR outlier counts.
    outlier_rows = []

    for column in OUTLIER_COLUMNS:
        values = raw_orders[column].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - (1.5 * iqr)
        upper = q3 + (1.5 * iqr)

        count = int(
            ((values < lower) | (values > upper)).sum()
        )

        outlier_rows.append(
            [
                column,
                q1,
                q3,
                iqr,
                lower,
                upper,
                count,
            ]
        )

    # Correlations with the refund target.
    numeric_columns = raw_orders.select_dtypes(
        include=[np.number]
    )

    correlations = (
        numeric_columns.corr()["refund_requested"]
        .drop(labels=["refund_requested"])
    )

    correlations = correlations.reindex(
        correlations.abs().sort_values(
            ascending=False
        ).index
    )

    correlation_rows = [
        [column, value]
        for column, value in correlations.items()
    ]

    # Refund rate by business groups.
    group_report_sections = []

    for group_column in ["city_tier", "payment_mode", "weather"]:

        grouped = (
            raw_orders.groupby(group_column)["refund_requested"]
            .agg(
                order_count="count",
                refund_rate="mean",
            )
            .reset_index()
        )

        grouped["refund_rate_pct"] = (
            grouped["refund_rate"] * 100
        )

        rows = []

        for _, row in grouped.iterrows():
            rows.append(
                [
                    row[group_column],
                    int(row["order_count"]),
                    row["refund_rate_pct"],
                ]
            )

        group_report_sections.extend(
            [
                "### Refund rate by {}".format(group_column),
                "",
                markdown_table(
                    ["Group", "Order count", "Refund rate (%)"],
                    rows,
                ),
                "",
            ]
        )

    report = [
        "# Part A — Exploratory Data Analysis",
        "",
        "## 1. Five-number summaries",
        "",
        "The following statistics were calculated from the raw orders.",
        "",
        markdown_table(
            [
                "Column",
                "Minimum",
                "Q1",
                "Median",
                "Q3",
                "Maximum",
            ],
            summary_rows,
        ),
        "",
        "## 2. Skewness",
        "",
        "- Most skewed column: **{}**.".format(most_skewed),
        "- Skewness value: {:.4f}.".format(strongest_skew),
        "- Reason: {}".format(skew_reason),
        "",
        "## 3. IQR outlier analysis",
        "",
        "Outliers are observations below Q1 - 1.5 x IQR or above "
        "Q3 + 1.5 x IQR.",
        "",
        markdown_table(
            [
                "Column",
                "Q1",
                "Q3",
                "IQR",
                "Lower fence",
                "Upper fence",
                "Outlier count",
            ],
            outlier_rows,
        ),
        "",
        "## 4. Correlations with refund_requested",
        "",
        "Numeric correlations are sorted by descending absolute "
        "correlation.",
        "",
        markdown_table(
            ["Numeric column", "Correlation"],
            correlation_rows,
        ),
        "",
        "## 5. Refund rates by business group",
        "",
    ]

    report.extend(group_report_sections)

    output_path = DOCS_DIR / "eda_findings.md"
    output_path.write_text("\n".join(report), encoding="utf-8")


def main():
    """Run the Part A data audit, cleaning and EDA pipeline."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Read the original raw files.
    raw_orders = read_orders(RAW_ORDERS)
    raw_tickets = read_tickets(RAW_TICKETS)

    # Audit and clean orders.
    audit = audit_orders(raw_orders)
    clean = clean_orders(raw_orders)

    # Save cleaned orders.
    clean_path = PROCESSED_DIR / "orders_clean.csv"
    clean.to_csv(clean_path, index=False)

    # Generate written reports.
    write_audit_report(raw_orders, clean)
    write_eda_report(raw_orders)

    # Print execution results.
    print("Raw orders shape:", audit["shape"])
    print("Raw duplicate rows:", audit["duplicate_rows"])
    print("Raw tickets shape:", raw_tickets.shape)
    print("Cleaned orders shape:", clean.shape)
    print("Missing values after cleaning:", int(clean.isna().sum().sum()))
    print(
        "Duplicate order IDs after cleaning:",
        int(clean["order_id"].duplicated().sum()),
    )
    print(
        "High-value orders flagged:",
        int(clean["is_high_value_order"].sum()),
    )

    print("Saved:", clean_path)
    print("Saved: docs/data_audit.md")
    print("Saved: docs/eda_findings.md")


if __name__ == "__main__":
    main()

