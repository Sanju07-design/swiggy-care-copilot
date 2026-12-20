# Model Registry

## Refund-risk models

| Version | Model | Purpose |
|---|---|---|
| v1 | Logistic Regression L2 | Reference/baseline interpretable model |
| v2 | Logistic Regression L2 | Model selected using training CV PR-AUC |

### v2 details

- Target: `refund_requested`
- Selected threshold: 0.70
- Test PR-AUC: 0.4623
- Test ROC-AUC: 0.7946
- Random state: 42

Model files are stored as joblib artifacts. The dataset is synthetic; these models are for the assignment and demonstration only.
