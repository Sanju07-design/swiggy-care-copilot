# Prediction Performance Benchmark

## Test setup

- Number of orders: 20
- Batch prediction: `predict_batch()` using engineered order features.
- Realtime prediction: sequential requests to the `/predict-risk` API.
- Model version: v2.
- Dataset: project synthetic order dataset.
- Both methods processed the same 20 orders.

## Results

| Measurement | Batch | Realtime API |
|---|---:|---:|
| Orders processed | 20 | 20 |
| Total duration (ms) | 52.55 | 138.77 |
| Average duration per order (ms) | 2.63 | 6.94 |

## Prediction consistency

- Matching order IDs: True
- Maximum absolute probability difference: 0.000000000000
- Agreement within 1e-9: True

## Interpretation

Batch processing handles multiple records in one run and avoids repeated
HTTP request overhead. Realtime API processing handles each cleaned order
as a separate request and performs request validation and feature
engineering for that order.

The timings are local measurements from this run, not production
throughput guarantees. They depend on the machine, model loading state,
and whether supporting components have already been initialized.
