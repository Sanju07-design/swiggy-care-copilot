# Refund-Risk Modelling Report

## Dataset and split

- Total orders: 4000
- Unique customers: 1048
- Target: `refund_requested`
- Refund rate: 10.67%
- Train/test split: 80%/20%
- Random state: 42
- Numeric and Boolean features: 36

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
| XGBoost Base | 0.7712 | 0.2448 | 0.5529 | 0.3394 | 0.7753 | 0.4732 |
| XGBoost Tuned | 0.7550 | 0.2419 | 0.6118 | 0.3467 | 0.7804 | 0.4715 |
| Logistic Regression L1 | 0.7400 | 0.2383 | 0.6588 | 0.3500 | 0.7942 | 0.4649 |
| Logistic Regression L2 | 0.7412 | 0.2393 | 0.6588 | 0.3511 | 0.7935 | 0.4635 |
| Random Forest Tuned | 0.8875 | 0.4590 | 0.3294 | 0.3836 | 0.7742 | 0.4520 |
| Random Forest | 0.9125 | 0.8571 | 0.2118 | 0.3396 | 0.7536 | 0.4380 |
| Dummy Baseline | 0.8938 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1062 |

## Cross-validation

Five-fold stratified cross-validation was performed on the training set.
Random Forest was tuned using GridSearchCV with 3 values each for n_estimators and max_depth.
XGBoost was tuned using RandomizedSearchCV with a fixed n_iter of 6.
The champion was selected using the highest mean five-fold validation ROC-AUC. The held-out test set was not used for champion selection.

Selected model: **XGBoost Tuned**

| Model | CV ROC-AUC (mean ± std) | CV PR-AUC (mean ± std) |
|---|---:|---:|
| Logistic Regression L2 | 0.7635 ± 0.0212 | 0.4076 ± 0.0589 |
| Random Forest | 0.7496 ± 0.0223 | 0.3774 ± 0.0558 |
| XGBoost Base | 0.7521 ± 0.0185 | 0.3848 ± 0.0538 |
| Random Forest Tuned | 0.7524 ± 0.0182 | 0.3734 ± 0.0560 |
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

Permutation importance was calculated on the held-out test set using ROC-AUC. Native model importance or absolute standardised logistic coefficients are also reported where available.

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


## Customer segmentation

| K | Inertia | Silhouette score |
|---:|---:|---:|
| 2 | 1473.634 | 0.5337 |
| 3 | 465.906 | 0.7000 |
| 4 | 362.448 | 0.5825 |
| 5 | 305.233 | 0.5777 |
| 6 | 260.350 | 0.4919 |

Selected K uses the highest silhouette score; inertia is the complementary elbow/compactness diagnostic.

| Segment | Business name | Customers | Mean orders/90d | Mean AOV (INR) | Mean tenure (days) | Order refund rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Occasional / High basket / Newer | 366 | 2.22 | 325.95 | 60.99 | 11.4074% |
| 1 | Frequent / Value basket / Established | 412 | 14.00 | 278.58 | 704.57 | 9.9040% |
| 2 | Frequent / High basket / Established | 270 | 5.12 | 740.00 | 510.99 | 12.7778% |

## Split class counts and baseline

- Training class counts: {0: 2858, 1: 342}
- Test class counts: {0: 715, 1: 85}
- Always-no-refund baseline accuracy: 0.8938.
Accuracy is misleading because approximately 89.3% of orders are non-refunds, so an always-negative classifier appears accurate while detecting no refund cases. Precision, recall, F1 and ROC-AUC better expose minority-class behaviour.

## Logistic Regression L2 confusion matrix

| Actual / Predicted | No refund | Refund |
|---|---:|---:|
| No refund | 537 | 178 |
| Refund | 29 | 56 |

## Training versus cross-validation ROC-AUC

| Model | Train ROC-AUC | CV ROC-AUC mean | CV std | Train-CV gap |
|---|---:|---:|---:|---:|
| Logistic Regression L2 | 0.7915 | 0.7635 | 0.0212 | 0.0279 |
| Random Forest | 1.0000 | 0.7496 | 0.0223 | 0.2503 |
| XGBoost Base | 0.9371 | 0.7521 | 0.0185 | 0.1850 |
| Random Forest Tuned | 0.9985 | 0.7524 | 0.0182 | 0.2461 |
| XGBoost Tuned | 0.8508 | 0.7676 | 0.0290 | 0.0832 |

A large positive train-minus-CV gap indicates possible overfitting; interpret it alongside cross-validation variability.

## Hyperparameter search

- Random Forest grid combinations: 9; best parameters: {'max_depth': 10, 'n_estimators': 300}; best CV ROC-AUC: 0.7524.
- XGBoost randomized candidates: 6; best parameters: {'subsample': 1.0, 'reg_lambda': 2.0, 'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 1.0}; best CV ROC-AUC: 0.7676.
- Tuning uses ROC-AUC because it evaluates ranking quality across thresholds without relying on a single default threshold in this imbalanced task.

## Threshold decision table

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total cost (INR) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 114 | 601 | 3 | 82 | 0.1201 | 0.9647 | 0.2135 | 9375 |
| 0.30 | 315 | 400 | 11 | 74 | 0.1561 | 0.8706 | 0.2648 | 7320 |
| 0.40 | 421 | 294 | 18 | 67 | 0.1856 | 0.7882 | 0.3004 | 6570 |
| 0.50 | 552 | 163 | 33 | 52 | 0.2419 | 0.6118 | 0.3467 | 6405 |

The cheapest threshold is selected on the held-out test set because the assignment explicitly requests it; this is a test-set decision and threshold-dependent performance may be optimistic.

## L1 and L2 regularisation

- L1 solver: liblinear; exactly-zero coefficients: 6.
- L2 solver: liblinear; exactly-zero coefficients: 0.
- Features removed by L1: delivery_distance_km, promised_eta_min, cuisine_category_North Indian, payment_mode_Wallet, segment_1, segment_2.

## Random Forest interpretation

- Out-of-bag score: 0.9019.

| Feature | Impurity importance | Permutation ROC-AUC mean | Permutation ROC-AUC std |
|---|---:|---:|---:|
| delay_min | 0.126793 | 0.020620 | 0.012091 |
| delay_ratio | 0.123754 | 0.038407 | 0.012272 |
| actual_delivery_min | 0.090162 | 0.007816 | 0.006570 |
| restaurant_rating | 0.062089 | 0.019320 | 0.012998 |
| value_per_item | 0.055522 | -0.002541 | 0.004747 |
| customer_tenure_days | 0.051087 | 0.000625 | 0.004051 |
| order_value_inr | 0.050796 | -0.004225 | 0.002576 |
| avg_order_value_inr | 0.049604 | 0.006450 | 0.003313 |
| delivery_distance_km | 0.049154 | -0.004482 | 0.003035 |
| customer_age | 0.045698 | -0.001376 | 0.003733 |

The leading impurity-ranked features are delay_min, delay_ratio, actual_delivery_min, restaurant_rating, value_per_item. These features make business sense because delivery delay and restaurant experience are direct drivers of customer dissatisfaction and refund requests. Features among these ten with no positive permutation signal are: value_per_item, order_value_inr, delivery_distance_km, customer_age. Impurity importance alone can overstate noise features.

## Fairness by city tier

| Group | Test orders | Actual positives | Predicted risky share | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Metro | 634 | 67 | 0.2397 | 0.2500 | 0.5672 | 0.2011 |
| Tier-2 | 166 | 18 | 0.3795 | 0.2222 | 0.7778 | 0.3311 |

Absolute Metro versus Tier-2 gaps: predicted risky share=0.1398, precision=0.0278, recall=0.2106, false-positive rate=0.1300. The predicted-risk-share, recall and false-positive-rate gaps are material and are not acceptable for an automated decision; the precision gap is comparatively small and provisionally acceptable for this synthetic evaluation. Tier-2 positive support is small, so all estimates are indicative only. A concrete mitigation to test is recalibration or a threshold review on a separate validation set, followed by a fresh subgroup evaluation and human approval.
