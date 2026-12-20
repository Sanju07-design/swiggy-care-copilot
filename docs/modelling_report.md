# Refund-Risk Modelling Report

## Dataset and split

- Total orders: 4000
- Unique customers: 1048
- Target: `refund_requested`
- Refund rate: 10.67%
- Train/test split: 80%/20%
- Random state: 42
- Numeric and Boolean features: 33

## Models evaluated

- Dummy prior baseline
- Logistic Regression with L1 regularisation
- Logistic Regression with L2 regularisation
- Random Forest with out-of-bag evaluation
- XGBoost baseline
- Tuned XGBoost

## Test-set model comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost Tuned | 0.7550 | 0.2419 | 0.6118 | 0.3467 | 0.7804 | 0.4715 |
| Logistic Regression L1 | 0.7425 | 0.2426 | 0.6706 | 0.3563 | 0.7957 | 0.4633 |
| Logistic Regression L2 | 0.7438 | 0.2436 | 0.6706 | 0.3574 | 0.7946 | 0.4623 |
| XGBoost Base | 0.7625 | 0.2388 | 0.5647 | 0.3357 | 0.7706 | 0.4598 |
| Random Forest | 0.9137 | 0.9000 | 0.2118 | 0.3429 | 0.7595 | 0.4448 |
| Dummy Baseline | 0.8938 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1062 |

## Cross-validation

Three-fold stratified cross-validation was performed on the training set.
The final model was selected using mean validation PR-AUC.

Selected model: **Logistic Regression L2**

| Model | Mean CV ROC-AUC | Mean CV PR-AUC |
|---|---:|---:|
| Logistic Regression L2 | 0.7633 | 0.4050 |
| Random Forest | 0.7632 | 0.3856 |
| XGBoost Base | 0.7460 | 0.3699 |
| XGBoost Tuned | Not separately reported | 0.3752 |

## Selected model test performance

- Threshold: 0.70
- Accuracy: 0.8738
- Precision: 0.4048
- Recall: 0.4000
- F1: 0.4024
- ROC-AUC: 0.7946
- PR-AUC: 0.4623

## Threshold cost analysis

- False-negative relative cost: 5
- False-positive relative cost: 1
- The threshold was selected using training-set out-of-fold predictions.
- Test-set threshold results are saved separately.

## Fairness analysis

Error rates were compared for Metro and Tier-2 city groups. Review the group sample sizes, recall and false-positive rates before operational use.

## Feature importance

Permutation importance was calculated on the held-out test set using average precision. Native model importance or absolute standardised logistic coefficients are also reported where available.

## Limitations

- The dataset is synthetic and does not establish real-world Swiggy performance.
- Relative error costs are working assumptions, not measured financial costs.
- Fairness metrics can be unstable for small subgroups.
- The model predicts the supplied refund-request target, not fraud or refund validity.

## Generated files

- `data/processed/model_comparison.csv`
- `data/processed/cross_validation_results.csv`
- `data/processed/threshold_cost_analysis.csv`
- `data/processed/fairness_by_city_tier.csv`
- `data/processed/feature_importance.csv`
- `models/refund_risk_v1.joblib`
- `models/refund_risk_v2.joblib`
- `models/xgboost_best_params.json`
