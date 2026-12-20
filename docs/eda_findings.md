# Part A — Exploratory Data Analysis

## 1. Five-number summaries

The following statistics were calculated from the raw orders.

| Column | Minimum | Q1 | Median | Q3 | Maximum |
| --- | --- | --- | --- | --- | --- |
| order_value_inr | 95 | 244.7500 | 312.0000 | 430.0000 | 8874 |
| delivery_distance_km | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 |
| actual_delivery_min | 13 | 39.0000 | 49.0000 | 59.0000 | 290 |
| restaurant_rating | 2.5000 | 3.7000 | 4.1000 | 4.4000 | 5.0000 |

## 2. Skewness

- Most skewed column: **order_value_inr**.
- Skewness value: 12.3420.
- Reason: It has a longer right tail, suggesting a relatively small number of unusually high observations.

## 3. IQR outlier analysis

Outliers are observations below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR.

| Column | Q1 | Q3 | IQR | Lower fence | Upper fence | Outlier count |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 244.7500 | 430.0000 | 185.2500 | -33.1250 | 707.8750 | 421 |
| delivery_distance_km | 2.4000 | 5.4000 | 3.0000 | -2.1000 | 9.9000 | 106 |
| actual_delivery_min | 39.0000 | 59.0000 | 20.0000 | 9.0000 | 89.0000 | 108 |
| restaurant_rating | 3.7000 | 4.4000 | 0.7000 | 2.6500 | 5.4500 | 13 |

## 4. Correlations with refund_requested

Numeric correlations are sorted by descending absolute correlation.

| Numeric column | Correlation |
| --- | --- |
| actual_delivery_min | 0.3343 |
| restaurant_rating | -0.1204 |
| order_hour | 0.0769 |
| items_count | 0.0512 |
| orders_last_90d | -0.0337 |
| avg_order_value_inr | 0.0334 |
| delivery_distance_km | 0.0197 |
| promised_eta_min | 0.0170 |
| customer_tenure_days | -0.0154 |
| customer_age | -0.0062 |
| order_value_inr | 0.0004 |

## 5. Refund rates by business group

### Refund rate by city_tier

| Group | Order count | Refund rate (%) |
| --- | --- | --- |
| Metro | 3242 | 10.0555 |
| Tier-2 | 838 | 13.1265 |

### Refund rate by payment_mode

| Group | Order count | Refund rate (%) |
| --- | --- | --- |
| Card | 758 | 10.9499 |
| Cash on Delivery | 696 | 12.0690 |
| UPI | 2208 | 10.0091 |
| Wallet | 418 | 11.4833 |

### Refund rate by weather

| Group | Order count | Refund rate (%) |
| --- | --- | --- |
| Clear | 3299 | 9.7908 |
| Rain | 781 | 14.4686 |
