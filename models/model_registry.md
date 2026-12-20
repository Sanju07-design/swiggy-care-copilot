# Model Registry

## Refund-risk models

| Version | Model | Purpose |
|---|---|---|
| v1 | Logistic Regression L2 | Reference/baseline interpretable model |
| v2 | XGBoost Tuned | Model selected using five-fold training CV ROC-AUC |

### v2 details

- Target: `refund_requested`
- Selected threshold: 0.50
- Test PR-AUC: 0.4715
- Test ROC-AUC: 0.7804
- Random state: 42

Model bundles are stored as both pickle and joblib artifacts. The dataset is synthetic; these models are for the assignment and demonstration only.
