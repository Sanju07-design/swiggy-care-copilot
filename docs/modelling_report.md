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
- Tuned Random Forest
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
| Random Forest Tuned | 0.8938 | 0.5000 | 0.2824 | 0.3609 | 0.7651 | 0.4344 |
| Dummy Baseline | 0.8938 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1062 |

## Cross-validation

Five-fold stratified cross-validation was performed on the training set.
Random Forest was tuned using GridSearchCV with 3 values each for n_estimators and max_depth.
XGBoost was tuned using RandomizedSearchCV with a fixed n_iter of 6.
The champion was selected using the highest mean five-fold validation ROC-AUC. The held-out test set was not used for champion selection.

Selected model: **XGBoost Tuned**

| Model | CV ROC-AUC (mean ± std) | CV PR-AUC (mean ± std) |
|---|---:|---:|
| Logistic Regression L2 | 0.7648 ± 0.0223 | 0.4074 ± 0.0588 |
| Random Forest | 0.7465 ± 0.0197 | 0.3816 ± 0.0605 |
| XGBoost Base | 0.7491 ± 0.0194 | 0.3735 ± 0.0484 |
| Random Forest Tuned | 0.7607 ± 0.0194 | 0.3805 ± 0.0545 |
| XGBoost Tuned | 0.7676 ± 0.0290 | 0.3853 ± 0.0477 |

## Selected model test performance

- Threshold: 0.50
- Accuracy: 0.7550
- Precision: 0.2419
- Recall: 0.6118
- F1: 0.3467
- ROC-AUC: 0.7804
- PR-AUC: 0.4715

## Threshold cost analysis

- False-negative cost: INR 120
- False-positive cost: INR 15
- Candidate thresholds: 0.20, 0.30, 0.40 and 0.50.
- Selected threshold: 0.50.
- The assignment threshold comparison selects the minimum-cost candidate on the held-out test set.
- Because the test set participates in threshold selection, threshold-dependent test metrics may be optimistic; production threshold tuning should use a separate validation set.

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
- `models/model_v1.pkl`
- `models/model_v2.pkl`
- `models/random_forest_best_params.json`
- `models/xgboost_best_params.json`
