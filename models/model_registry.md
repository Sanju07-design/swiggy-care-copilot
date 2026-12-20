# Model Registry

| Version | File | Training data | Model type | Key configuration | Test ROC-AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression L2 | StandardScaler in Pipeline; C=1.0; liblinear; class_weight=balanced | 0.7946 | 0.3574 | 2026-12-20 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | XGBoost Tuned | 100 estimators; depth 3; learning_rate 0.03; subsample 1.0; colsample_bytree 1.0; reg_lambda 2.0 | 0.7804 | 0.3467 | 2026-12-20 |

## Selection and threshold

- v2 was selected by mean five-fold stratified training ROC-AUC (0.7676 ± 0.0290), not by held-out test performance.
- The selected threshold is 0.50 under the assignment's INR 15 false-positive / INR 120 false-negative cost calculation.
- The threshold was selected on the held-out test set because the assignment explicitly requests this; threshold-dependent test metrics are consequently optimistic.
- Serialized compatibility copies are also stored as `models/refund_risk_v1.joblib` and `models/refund_risk_v2.joblib`.

All records are synthetic and the models are for academic demonstration, not production decisions.
