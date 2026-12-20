# Part A — Data Audit and Cleaning Report

## Environment versions

- Python: 3.9.25
- NumPy: 1.26.4
- Pandas: 2.2.3

## Raw dataset overview

- Raw dataset shape: 4080 rows and 21 columns.
- Fully duplicated rows: 80.
- Cleaned dataset shape: 4000 rows and 22 columns.
- Total missing values after cleaning: 0.
- Duplicate order IDs after cleaning: 0.

## Column data types

| Column | Data type |
| --- | --- |
| order_id | object |
| customer_id | object |
| order_date | object |
| order_hour | int64 |
| city | object |
| city_tier | object |
| cuisine_category | object |
| membership_level | object |
| payment_mode | object |
| weather | object |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

## Missing values in raw orders

| Column | Missing values |
| --- | --- |
| order_id | 0 |
| customer_id | 0 |
| order_date | 0 |
| order_hour | 0 |
| city | 0 |
| city_tier | 0 |
| cuisine_category | 0 |
| membership_level | 0 |
| payment_mode | 0 |
| weather | 0 |
| items_count | 0 |
| order_value_inr | 0 |
| delivery_distance_km | 0 |
| promised_eta_min | 0 |
| actual_delivery_min | 0 |
| restaurant_rating | 169 |
| customer_age | 195 |
| customer_tenure_days | 0 |
| orders_last_90d | 0 |
| avg_order_value_inr | 0 |
| refund_requested | 0 |

## Numeric descriptive statistics

| Statistic | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 3911.0000 | 3885.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 |
| mean | 17.2833 | 3.5892 | 397.3439 | 4.1320 | 36.5123 | 50.9583 | 4.0840 | 40.7977 | 557.5735 | 10.9130 | 370.7203 | 0.1069 |
| std | 3.7804 | 1.5836 | 370.3997 | 2.3687 | 9.9172 | 18.8397 | 0.4919 | 13.8887 | 293.4215 | 5.7751 | 184.1743 | 0.3090 |
| min | 10.0000 | 1.0000 | 95.0000 | 0.4000 | 15.0000 | 13.0000 | 2.5000 | 18.0000 | 3.0000 | 1.0000 | 156.0000 | 0.0000 |
| 25% | 14.0000 | 2.0000 | 244.7500 | 2.4000 | 29.0000 | 39.0000 | 3.7000 | 28.0000 | 417.7500 | 5.0000 | 262.0000 | 0.0000 |
| 50% | 18.0000 | 3.0000 | 312.0000 | 3.7000 | 35.0000 | 49.0000 | 4.1000 | 41.0000 | 588.0000 | 13.0000 | 298.5000 | 0.0000 |
| 75% | 20.0000 | 5.0000 | 430.0000 | 5.4000 | 42.0000 | 59.0000 | 4.4000 | 53.0000 | 755.0000 | 15.0000 | 355.0000 | 0.0000 |
| max | 23.0000 | 9.0000 | 8874.0000 | 14.0000 | 80.0000 | 290.0000 | 5.0000 | 65.0000 | 1309.0000 | 22.0000 | 963.0000 | 1.0000 |

## Cleaning decisions

### 1. Duplicate removal

Exact duplicate rows were removed using `drop_duplicates(keep='first')`. This removes duplicate copies while preserving the original record for each order.

### 2. Date conversion

The order_date column was converted from text into a datetime column using the explicit `%d-%m-%Y` format.

### 3. Restaurant rating imputation

Missing restaurant ratings were replaced with the median value of 4.1000. The median is less sensitive to extreme observations than the mean.

### 4. Customer age imputation

Missing customer ages were replaced with the median value of 41.0000. Median imputation provides a representative value without being strongly influenced by unusually high or low ages.

### 5. High-value order outliers

The order-value IQR lower fence is -31.0000 INR and the upper fence is 705.0000 INR. A total of 410 orders were flagged using the 1.5 x IQR rule.

These orders were retained instead of being deleted. An unusually high order value may represent a legitimate business transaction, and deleting it would remove useful information from the dataset.

### 6. Distance-band boundaries

The manually selected distance-band edges are [0, 2, 4, 6, 8, 10, 12, 14.000001] km. Every generated delivery distance must fall into one of the defined bands.

### 7. Membership ordinal encoding

Membership levels are encoded as Basic = 0, Silver = 1 and Gold = 2. This preserves the actual business hierarchy of membership levels.

Alphabetical integer encoding would assign numbers based on the spelling of labels instead of their business importance. That could incorrectly represent the ordering of membership levels to a model.

### 8. Feature scaling

Scaling is not performed in the feature engineering function. The Part B modelling scaler will be fitted only on training data and then applied to test data, avoiding test-set information leakage during model fitting.

### 9. Known simplification

The cleaning medians and IQR fences are calculated using all available order rows. Customer segmentation is also performed on all customer rows by design, as specified in the assignment. This is a known simplification; predictive modelling scaling will still be restricted to the training split.
