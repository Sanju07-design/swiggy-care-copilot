# Model Registry

| Version | File | Training data | Model type | Key configuration | Test ROC-AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv | Logistic Regression L2 | StandardScaler; C=1.0; liblinear; balanced | 0.7935 | 0.3511 | 2026-12-20 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv | XGBoost Tuned | subsample=1.0; reg_lambda=2.0; n_estimators=100; max_depth=3; learning_rate=0.03; colsample_bytree=1.0 | 0.7804 | 0.3467 | 2026-12-20 |

- v2 selected using five-fold stratified training CV ROC-AUC: 0.7676.
- Selected threshold: 0.50; false-negative cost INR 120; false-positive cost INR 15.
- Threshold selection uses the held-out test set because the assignment explicitly requests it; threshold-dependent metrics may be optimistic.
- The dataset is synthetic; models are for academic demonstration only.
