# Customer Segmentation Report

## Method

K-Means clustering was applied to customer-level data.
One row per customer was created before clustering.

The three clustering variables were:
- Orders in the last 90 days
- Average order value (INR)
- Customer tenure (days)

The variables were standardised using StandardScaler.
K values from 2 through 6 were evaluated using inertia and silhouette score.

## Selected model: K=3

## Model evaluation

| K | Inertia | Silhouette score |
|---:|---:|---:|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

## Segment profiles

| Cluster | Customers | Median orders (90d) | Median average order value (INR) | Median tenure (days) | Segment label |
|---:|---:|---:|---:|---:|---|
| 0 | 366 | 2.0 | 325.00 | 62.0 | Low frequency | High spend | Newer |
| 1 | 412 | 14.0 | 278.50 | 689.0 | High frequency | Low spend | Established |
| 2 | 270 | 5.0 | 741.00 | 516.5 | High frequency | High spend | Established |

## Output files

- `data/processed/segment_metrics.csv`
- `data/processed/customer_segments.csv`
- `data/processed/segment_profiles.csv`
- `models/customer_segmentation.joblib`
