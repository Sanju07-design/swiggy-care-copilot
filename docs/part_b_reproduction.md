# Part B - Reproducible Segmentation and Refund-Risk Modelling

This note records the dependency order and the design choices used by the Part B scripts.

## Ordered execution

Run these commands from the repository root:

```bash
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
```

## Segmentation

`src/segments.py` creates one customer row per `customer_id` using orders_last_90d, avg_order_value_inr and customer_tenure_days. It standardises these columns, evaluates K-Means for K=2..6 with random_state=42, reports inertia and silhouette score, chooses the maximum silhouette score, attaches segment labels to orders, creates one-hot segment columns and saves `models/segmenter.pkl`.

The script writes `data/processed/customer_segments.csv`, `data/processed/segment_profiles.csv`, `data/processed/segment_metrics.csv` and `data/processed/orders_model.csv`. Clustering statistics use all customers as the assignment specifies; this is a documented transductive simplification.

## Refund-risk modelling

`src/train.py` reads `orders_model.csv`, holds out 20% using stratified random_state=42, fits scaling only inside the training pipelines, compares logistic regression, random forest and XGBoost, and tunes the forest and XGBoost with five-fold stratified CV. The champion is selected using mean CV ROC-AUC. The held-out test set is used for the cost-threshold table only because the brief explicitly requires that decision.

The report includes split class counts, baseline accuracy, confusion matrix, train-versus-CV gaps, search sizes and parameters, threshold costs, L1/L2 coefficient sparsity, Random Forest impurity and ROC-AUC permutation importance, and Metro/Tier-2 fairness metrics. The model registry is regenerated from the same training run.

## Inference compatibility

`src/predict.py` loads either `model_v1.pkl` or `model_v2.pkl`. For cleaned orders it calls the Part A feature builder and obtains the segment from `customer_segments.csv`; the feature columns are then arranged in the exact order stored in the trained model bundle. Batch prediction verifies the first 20 probabilities against independent single-order predictions to 1e-9 before writing its CSV output.

## Reproducibility warning

A model binary must be regenerated after changing the modelling input from `orders_features.csv` to `orders_model.csv`. Do not mix model bundles from an earlier feature schema with newly generated segment-aware data. Re-run Part B before serving the API, then run the regression suite and update the reports.
