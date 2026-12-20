# Customer Segmentation Report

## Method

One row per customer was formed from the engineered order table. The three clustering variables were standardised with StandardScaler; K-Means was evaluated for K=2..6 using random_state=42 and n_init=20.

| K | Inertia | Silhouette score |
|---:|---:|---:|
| 2 | 1473.634 | 0.5337 |
| 3 | 465.906 | 0.7000 |
| 4 | 362.448 | 0.5825 |
| 5 | 305.233 | 0.5777 |
| 6 | 260.350 | 0.4919 |

Selected K=3: the highest silhouette score was used to balance cluster separation, while inertia was reviewed for diminishing returns. The choice does not minimise inertia alone.

## Segment profiles

| Segment | Business name | Customers | Mean orders/90d | Mean AOV (INR) | Mean tenure (days) | Order refund rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Occasional / High basket / Newer | 366 | 2.22 | 325.95 | 60.99 | 11.4074% |
| 1 | Frequent / Value basket / Established | 412 | 14.00 | 278.58 | 704.57 | 9.9040% |
| 2 | Frequent / High basket / Established | 270 | 5.12 | 740.00 | 510.99 | 12.7778% |

## Integration

- data/processed/customer_segments.csv contains the customer-to-segment mapping.
- data/processed/orders_model.csv joins segments to orders and includes one-hot segment_* columns.
- models/segmenter.pkl stores the fitted scaler, K-Means model and feature names.
- Customer clustering and its profile statistics use all rows by assignment design; this is a known transductive simplification.
