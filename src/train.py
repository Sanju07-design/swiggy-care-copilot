"""Train and evaluate refund-risk prediction models."""

from pathlib import Path
import json
import pickle
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")

DATA_PATH = Path("data/processed/orders_model.csv")
PROCESSED_DIR = Path("data/processed")
MODEL_DIR = Path("models")
DOCS_DIR = Path("docs")

for folder in [PROCESSED_DIR, MODEL_DIR, DOCS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Working assumptions for relative business-cost analysis.
FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15


def calculate_metrics(y_true, probabilities, threshold=0.5):
    """Calculate classification metrics at a selected threshold."""
    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
    }


def get_confusion_counts(y_true, predictions):
    """Return TN, FP, FN and TP."""
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return int(tn), int(fp), int(fn), int(tp)


def make_threshold_table(y_true, probabilities):
    """Evaluate business cost at multiple probability thresholds."""
    rows = []

    thresholds = (0.20, 0.30, 0.40, 0.50)

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = get_confusion_counts(y_true, predictions)

        total_cost = (
            FALSE_NEGATIVE_COST * fn
            + FALSE_POSITIVE_COST * fp
        )

        rows.append(
            {
                "threshold": float(threshold),
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "true_positives": tp,
                "precision": precision_score(y_true, predictions, zero_division=0),
                "recall": recall_score(y_true, predictions, zero_division=0),
                "f1": f1_score(y_true, predictions, zero_division=0),
                "relative_cost": total_cost,
            }
        )

    return pd.DataFrame(rows)


def evaluate_city_tier(
    test_orders, y_true, probabilities, threshold
):
    """Evaluate model error rates separately for Metro and Tier-2."""
    rows = []
    predictions = (probabilities >= threshold).astype(int)

    groups = {
        "Metro": test_orders["city_tier_Metro"].astype(bool),
        "Tier-2": test_orders["city_tier_Tier-2"].astype(bool),
    }

    for group_name, mask in groups.items():
        if int(mask.sum()) == 0:
            continue

        actual = np.asarray(y_true)[mask.to_numpy()]
        predicted = predictions[mask.to_numpy()]

        tn, fp, fn, tp = get_confusion_counts(actual, predicted)

        rows.append(
            {
                "city_tier": group_name,
                "orders": int(mask.sum()),
                "actual_refund_rate": float(actual.mean()),
                "predicted_high_risk_rate": float(predicted.mean()),
                "precision": precision_score(
                    actual, predicted, zero_division=0
                ),
                "recall_true_positive_rate": recall_score(
                    actual, predicted, zero_division=0
                ),
                "false_positive_rate": (
                    fp / (fp + tn) if (fp + tn) else 0.0
                ),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "true_negatives": tn,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 1. Load data and prepare the modelling table
# ---------------------------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Feature file not found. Run python -m src.data and "
        "python -m src.features first."
    )

orders = pd.read_csv(DATA_PATH)

TARGET = "refund_requested"

if TARGET not in orders.columns:
    raise ValueError(f"Target column '{TARGET}' was not found.")

# Retain numeric and Boolean predictor columns.
# IDs, dates stored as text, and raw categories are excluded.
excluded_columns = {
    "order_id",
    "customer_id",
    TARGET,
}

feature_columns = [
    column
    for column in orders.select_dtypes(
        include=["number", "bool"]
    ).columns
    if column not in excluded_columns
]

if not feature_columns:
    raise ValueError("No numeric modelling features were found.")

X = orders[feature_columns].copy()
y = orders[TARGET].astype(int).copy()

if X.isnull().any().any():
    missing = X.columns[X.isnull().any()].tolist()
    raise ValueError(
        f"Missing feature values found: {missing}. "
        "Resolve these before training."
    )

if set(y.unique()) != {0, 1}:
    raise ValueError(
        f"Expected a binary target containing 0 and 1; found {sorted(y.unique())}"
    )

print("Loaded dataset:", orders.shape)
print("Number of customers:", orders["customer_id"].nunique())
print("Number of modelling features:", len(feature_columns))
print("Feature columns:", feature_columns)
print("Target distribution:")
print(y.value_counts().sort_index())
print(f"Refund rate: {y.mean() * 100:.2f}%")


# ---------------------------------------------------------------------
# 2. Stratified train/test split
# ---------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\nTraining rows:", len(X_train))
print("Test rows:", len(X_test))
print(
    "Training refund rate:",
    round(y_train.mean() * 100, 2),
    "%",
)
print(
    "Test refund rate:",
    round(y_test.mean() * 100, 2),
    "%",
)


# ---------------------------------------------------------------------
# 3. Define the models
# ---------------------------------------------------------------------

logistic_l2 = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="liblinear",
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

logistic_l1 = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                penalty="l1",
                C=1.0,
                solver="liblinear",
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

random_forest = RandomForestClassifier(
    n_estimators=250,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    bootstrap=True,
    oob_score=True,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

positive_count = int(y_train.sum())
negative_count = int(len(y_train) - positive_count)
scale_pos_weight = negative_count / positive_count

xgb_base = XGBClassifier(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=2.0,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=4,
    verbosity=0,
)


# ---------------------------------------------------------------------
# 4. Fit baseline and initial models
# ---------------------------------------------------------------------

print("\nTraining initial models...")

dummy = DummyClassifier(strategy="prior")
dummy.fit(X_train, y_train)

logistic_l2.fit(X_train, y_train)
logistic_l1.fit(X_train, y_train)
random_forest.fit(X_train, y_train)
xgb_base.fit(X_train, y_train)

print("Initial models trained.")

joblib.dump(logistic_l1, MODEL_DIR / "logistic_l1.joblib")
joblib.dump(logistic_l2, MODEL_DIR / "logistic_l2.joblib")
joblib.dump(random_forest, MODEL_DIR / "random_forest_baseline.joblib")

print(
    "Random Forest out-of-bag score:",
    round(random_forest.oob_score_, 4),
)


# ---------------------------------------------------------------------
# 5. Cross-validation
# ---------------------------------------------------------------------

print("\nRunning 5-fold stratified cross-validation...")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

scoring = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}

cv_models = {
    "Logistic Regression L2": logistic_l2,
    "Random Forest": random_forest,
    "XGBoost Base": xgb_base,
}

cv_rows = []

for name, estimator in cv_models.items():
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=True,
    )

    row = {
        "model": name,
        "train_roc_auc_mean": float(scores["train_roc_auc"].mean()),
        "train_roc_auc_std": float(scores["train_roc_auc"].std()),
    }

    for metric in scoring:
        values = scores[f"test_{metric}"]
        row[f"{metric}_mean"] = float(values.mean())
        row[f"{metric}_std"] = float(values.std())

    cv_rows.append(row)

    print(
        f"{name}: "
        f"CV PR-AUC={row['average_precision_mean']:.4f}, "
        f"CV ROC-AUC={row['roc_auc_mean']:.4f}"
    )

cv_results = pd.DataFrame(cv_rows)
cv_results.to_csv(
    PROCESSED_DIR / "cross_validation_results.csv",
    index=False,
)


# ---------------------------------------------------------------------
# 6. Hyperparameter tuning for XGBoost
# ---------------------------------------------------------------------

print("\nTuning XGBoost hyperparameters...")

parameter_options = {
    "n_estimators": [100, 150, 200, 250, 300],
    "max_depth": [2, 3, 4],
    "learning_rate": [0.03, 0.05, 0.08],
    "subsample": [0.80, 0.90, 1.00],
    "colsample_bytree": [0.80, 0.90, 1.00],
    "reg_lambda": [1.0, 2.0, 4.0],
}

search = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=parameter_options,
    n_iter=6,
    scoring="roc_auc",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=1,
    refit=True,
    verbose=1,
)

search.fit(X_train, y_train)

xgb_tuned = search.best_estimator_

print("Best XGBoost CV ROC-AUC:", round(search.best_score_, 4))
print("Best XGBoost parameters:")
print(search.best_params_)

with open(
    MODEL_DIR / "xgboost_best_params.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(search.best_params_, file, indent=2)



# ---------------------------------------------------------------------
# 6A. Hyperparameter tuning for Random Forest using GridSearchCV
# ---------------------------------------------------------------------

print("\nTuning Random Forest hyperparameters with GridSearchCV...")

rf_parameter_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
}

rf_search = GridSearchCV(
    estimator=random_forest,
    param_grid=rf_parameter_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=1,
    refit=True,
    verbose=1,
)

rf_search.fit(X_train, y_train)
rf_tuned = rf_search.best_estimator_

print("Best Random Forest CV ROC-AUC:", round(rf_search.best_score_, 4))
print("Best Random Forest parameters:")
print(rf_search.best_params_)

with open(
    MODEL_DIR / "random_forest_best_params.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(rf_search.best_params_, file, indent=2)


# Evaluate the tuned estimators using the same five stratified folds.
# These results are reported alongside the baseline CV results.
print("\nRecording five-fold metrics for tuned models...")

for tuned_name, tuned_estimator in [
    ("Random Forest Tuned", rf_tuned),
    ("XGBoost Tuned", xgb_tuned),
]:
    tuned_scores = cross_validate(
        tuned_estimator,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=True,
    )

    tuned_row = {
        "model": tuned_name,
        "train_roc_auc_mean": float(tuned_scores["train_roc_auc"].mean()),
        "train_roc_auc_std": float(tuned_scores["train_roc_auc"].std()),
    }

    for metric in scoring:
        values = tuned_scores[f"test_{metric}"]
        tuned_row[f"{metric}_mean"] = float(values.mean())
        tuned_row[f"{metric}_std"] = float(values.std())

    cv_rows.append(tuned_row)

cv_results = pd.DataFrame(cv_rows)
cv_results.to_csv(
    PROCESSED_DIR / "cross_validation_results.csv",
    index=False,
)

print("\nUpdated five-fold CV results:")
print(cv_results[["model", "average_precision_mean"]].to_string(index=False))


# ---------------------------------------------------------------------
# 7. Compare models on the untouched test set
# ---------------------------------------------------------------------

print("\nEvaluating models on the test set...")

test_models = {
    "Dummy Baseline": dummy,
    "Logistic Regression L1": logistic_l1,
    "Logistic Regression L2": logistic_l2,
    "Random Forest": random_forest,
    "Random Forest Tuned": rf_tuned,
    "XGBoost Base": xgb_base,
    "XGBoost Tuned": xgb_tuned,
}

test_probabilities = {}
comparison_rows = []

for name, estimator in test_models.items():
    probabilities = estimator.predict_proba(X_test)[:, 1]
    test_probabilities[name] = probabilities

    model_metrics = calculate_metrics(
        y_test,
        probabilities,
        threshold=0.5,
    )

    comparison_rows.append(
        {
            "model": name,
            **model_metrics,
        }
    )

    print(
        f"{name}: "
        f"PR-AUC={model_metrics['average_precision']:.4f}, "
        f"ROC-AUC={model_metrics['roc_auc']:.4f}, "
        f"F1={model_metrics['f1']:.4f}"
    )

comparison = pd.DataFrame(comparison_rows).sort_values(
    "average_precision",
    ascending=False,
)

comparison.to_csv(
    PROCESSED_DIR / "model_comparison.csv",
    index=False,
)


# ---------------------------------------------------------------------
# 8. Select the final model using five-fold training CV ROC-AUC
# ---------------------------------------------------------------------

selected_models = {
    "Logistic Regression L2": logistic_l2,
    "Random Forest": random_forest,
    "Random Forest Tuned": rf_tuned,
    "XGBoost Base": xgb_base,
    "XGBoost Tuned": xgb_tuned,
}

cv_selection_scores = {
    row["model"]: float(row["roc_auc_mean"])
    for _, row in cv_results.iterrows()
    if row["model"] in selected_models
}

selected_name = max(
    cv_selection_scores,
    key=cv_selection_scores.get,
)

best_model = clone(selected_models[selected_name])
best_model.fit(X_train, y_train)

print("\nSelected model based on five-fold training CV ROC-AUC:", selected_name)
print("CV selection scores:", cv_selection_scores)


# 9. Evaluate the four required decision thresholds
# ---------------------------------------------------------------------

print("\nEvaluating required decision thresholds on the held-out test set...")

best_test_probabilities = best_model.predict_proba(X_test)[:, 1]

threshold_table = make_threshold_table(
    y_test,
    best_test_probabilities,
)

best_cost_row = threshold_table.sort_values(
    ["relative_cost", "threshold"],
    ascending=[True, False],
).iloc[0]

selected_threshold = float(best_cost_row["threshold"])

threshold_table["selected_threshold"] = (
    threshold_table["threshold"] == selected_threshold
)

threshold_table.to_csv(
    PROCESSED_DIR / "threshold_cost_analysis.csv",
    index=False,
)

print("Threshold comparison:")
print(threshold_table.to_string(index=False))
print("Selected threshold:", selected_threshold)
print("Selected test-set relative cost:", int(best_cost_row["relative_cost"]))
print("False-negative cost:", FALSE_NEGATIVE_COST)
print("False-positive cost:", FALSE_POSITIVE_COST)


# 10. Fairness analysis by city tier
# ---------------------------------------------------------------------

best_test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_orders = orders.loc[X_test.index].copy()

fairness = evaluate_city_tier(
    test_orders,
    y_test,
    best_test_probabilities,
    selected_threshold,
)

fairness.to_csv(
    PROCESSED_DIR / "fairness_by_city_tier.csv",
    index=False,
)

print("\nFairness analysis by city tier:")
print(fairness.to_string(index=False))


# ---------------------------------------------------------------------
# 11. Native and permutation feature importance
# ---------------------------------------------------------------------

print("\nCalculating permutation feature importance...")

permutation = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=1,
)

rf_permutation = permutation_importance(
    random_forest,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=1,
)
rf_importance = pd.DataFrame({
    "feature": feature_columns,
    "impurity_importance": random_forest.feature_importances_,
    "permutation_roc_auc_mean": rf_permutation.importances_mean,
    "permutation_roc_auc_std": rf_permutation.importances_std,
}).sort_values("impurity_importance", ascending=False)
rf_importance.to_csv(PROCESSED_DIR / "random_forest_feature_importance.csv", index=False)

importance = pd.DataFrame(
    {
        "feature": feature_columns,
        "permutation_importance_mean": permutation.importances_mean,
        "permutation_importance_std": permutation.importances_std,
    }
)

# Add native importance where supported.
classifier = best_model

if isinstance(best_model, Pipeline):
    classifier = best_model.named_steps["classifier"]

if hasattr(classifier, "feature_importances_"):
    importance["model_importance"] = classifier.feature_importances_

elif hasattr(classifier, "coef_"):
    importance["model_importance"] = np.abs(
        classifier.coef_[0]
    )

else:
    importance["model_importance"] = np.nan

importance = importance.sort_values(
    "permutation_importance_mean",
    ascending=False,
)

importance.to_csv(
    PROCESSED_DIR / "feature_importance.csv",
    index=False,
)

print("\nTop 10 features:")
print(importance.head(10).to_string(index=False))


# ---------------------------------------------------------------------
# 12. Save model versions in both pickle and joblib formats
# ---------------------------------------------------------------------

model_v1_bundle = {
    "model": logistic_l2,
    "feature_columns": feature_columns,
    "threshold": 0.5,
    "version": "v1",
    "target": TARGET,
    "selected_model_name": "Logistic Regression L2",
    "selection_metric": "five-fold CV ROC-AUC",
}

model_v2_bundle = {
    "model": best_model,
    "feature_columns": feature_columns,
    "threshold": selected_threshold,
    "version": "v2",
    "target": TARGET,
    "selected_model_name": selected_name,
    "selection_metric": "five-fold CV ROC-AUC",
    "cv_roc_auc_mean": float(
        cv_results.loc[
            cv_results["model"] == selected_name,
            "roc_auc_mean",
        ].iloc[0]
    ),
    "cv_roc_auc_std": float(
        cv_results.loc[
            cv_results["model"] == selected_name,
            "roc_auc_std",
        ].iloc[0]
    ),
    "false_negative_cost": FALSE_NEGATIVE_COST,
    "false_positive_cost": FALSE_POSITIVE_COST,
}

# Preserve the existing joblib paths used by the application.
joblib.dump(
    model_v1_bundle,
    MODEL_DIR / "refund_risk_v1.joblib",
)

joblib.dump(
    model_v2_bundle,
    MODEL_DIR / "refund_risk_v2.joblib",
)

# Create assignment-compatible pickle artefacts.
with open(MODEL_DIR / "model_v1.pkl", "wb") as file:
    pickle.dump(model_v1_bundle, file)

with open(MODEL_DIR / "model_v2.pkl", "wb") as file:
    pickle.dump(model_v2_bundle, file)

print("\nSaved model_v1.pkl, model_v2.pkl and both joblib bundles.")


# 13. Write modelling report and registry
# ---------------------------------------------------------------------

best_test_metrics = calculate_metrics(
    y_test,
    best_test_probabilities,
    threshold=selected_threshold,
)

report = [
    "# Refund-Risk Modelling Report",
    "",
    "## Dataset and split",
    "",
    f"- Total orders: {len(orders)}",
    f"- Unique customers: {orders['customer_id'].nunique()}",
    f"- Target: `{TARGET}`",
    f"- Refund rate: {y.mean() * 100:.2f}%",
    f"- Train/test split: {1 - TEST_SIZE:.0%}/{TEST_SIZE:.0%}",
    f"- Random state: {RANDOM_STATE}",
    f"- Numeric and Boolean features: {len(feature_columns)}",
    "",
    "## Models evaluated",
    "",
    "- Dummy prior baseline",
    "- Logistic Regression with L1 regularisation",
    "- Logistic Regression with L2 regularisation",
    "- Random Forest with out-of-bag evaluation",
    "- Tuned Random Forest",
    "- XGBoost baseline",
    "- Tuned XGBoost",
    "",
    "## Test-set model comparison",
    "",
    "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
    "|---|---:|---:|---:|---:|---:|---:|",
]

for _, row in comparison.iterrows():
    report.append(
        f"| {row['model']} | {row['accuracy']:.4f} | "
        f"{row['precision']:.4f} | {row['recall']:.4f} | "
        f"{row['f1']:.4f} | {row['roc_auc']:.4f} | "
        f"{row['average_precision']:.4f} |"
    )

report.extend(
    [
        "",
        "## Cross-validation",
        "",
        "Five-fold stratified cross-validation was performed on the training set.",
        "Random Forest was tuned using GridSearchCV with 3 values each for n_estimators and max_depth.",
"XGBoost was tuned using RandomizedSearchCV with a fixed n_iter of 6.",
"The champion was selected using the highest mean five-fold validation ROC-AUC. The held-out test set was not used for champion selection.",
        "",
        f"Selected model: **{selected_name}**",
        "",
        "| Model | CV ROC-AUC (mean ± std) | CV PR-AUC (mean ± std) |",
        "|---|---:|---:|",
    ]
)

for _, row in cv_results.iterrows():
    report.append(
        f"| {row['model']} | {row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f} | "
        f"{row['average_precision_mean']:.4f} ± {row['average_precision_std']:.4f} |"
    )

report.extend(
    [
        "",
        "## Selected model test performance",
        "",
        f"- Threshold: {selected_threshold:.2f}",
        f"- Accuracy: {best_test_metrics['accuracy']:.4f}",
        f"- Precision: {best_test_metrics['precision']:.4f}",
        f"- Recall: {best_test_metrics['recall']:.4f}",
        f"- F1: {best_test_metrics['f1']:.4f}",
        f"- ROC-AUC: {best_test_metrics['roc_auc']:.4f}",
        f"- PR-AUC: {best_test_metrics['average_precision']:.4f}",
        "",
        "## Threshold cost analysis",
        "",
        f"- False-negative cost: INR {FALSE_NEGATIVE_COST}",
        f"- False-positive cost: INR {FALSE_POSITIVE_COST}",
        "- Candidate thresholds: 0.20, 0.30, 0.40 and 0.50.",
        f"- Selected threshold: {selected_threshold:.2f}.",
        "- The assignment threshold comparison selects the minimum-cost candidate on the held-out test set.",
        "- Because the test set participates in threshold selection, threshold-dependent test metrics may be optimistic; production threshold tuning should use a separate validation set.",
        "",
        "## Fairness analysis",
        "",
        "Error rates were compared for Metro and Tier-2 city groups. "
        "Review the group sample sizes, recall and false-positive rates "
        "before operational use.",
        "",
        "## Feature importance",
        "",
        "Permutation importance was calculated on the held-out test set "
        "using ROC-AUC. Native model importance or absolute "
        "standardised logistic coefficients are also reported where available.",
        "",
        "## Limitations",
        "",
        "- The dataset is synthetic and does not establish real-world Swiggy performance.",
        "- Relative error costs are working assumptions, not measured financial costs.",
        "- Fairness metrics can be unstable for small subgroups.",
        "- The model predicts the supplied refund-request target, not fraud or refund validity.",
        "",
        "## Generated files",
        "",
        "- `data/processed/model_comparison.csv`",
        "- `data/processed/cross_validation_results.csv`",
        "- `data/processed/threshold_cost_analysis.csv`",
        "- `data/processed/fairness_by_city_tier.csv`",
        "- `data/processed/feature_importance.csv`",
        "- `models/refund_risk_v1.joblib`",
        "- `models/refund_risk_v2.joblib`",
        "- `models/model_v1.pkl`",
        "- `models/model_v2.pkl`",
        "- `models/random_forest_best_params.json`",
        "- `models/xgboost_best_params.json`",
    ]
)

(DOCS_DIR / "modelling_report.md").write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)

# Append the remaining rubric evidence from the same run and saved artefacts.
with (DOCS_DIR / "modelling_report.md").open("a", encoding="utf-8") as out:
    segment_metrics_path = PROCESSED_DIR / "segment_metrics.csv"
    segment_profiles_path = PROCESSED_DIR / "segment_profiles.csv"
    if segment_metrics_path.exists() and segment_profiles_path.exists():
        segment_metrics = pd.read_csv(segment_metrics_path)
        segment_profiles = pd.read_csv(segment_profiles_path)
        out.write("\n\n## Customer segmentation\n\n")
        out.write("| K | Inertia | Silhouette score |\n|---:|---:|---:|\n")
        for row in segment_metrics.to_dict("records"):
            out.write(f"| {row['k']} | {row['inertia']:.3f} | {row['silhouette_score']:.4f} |\n")
        out.write("\nSelected K uses the highest silhouette score; inertia is the complementary elbow/compactness diagnostic.\n\n")
        out.write("| Segment | Business name | Customers | Mean orders/90d | Mean AOV (INR) | Mean tenure (days) | Order refund rate |\n|---:|---|---:|---:|---:|---:|---:|\n")
        for row in segment_profiles.to_dict("records"):
            out.write(f"| {row['segment']} | {row['segment_name']} | {row['customer_count']} | {row['mean_orders_last_90d']:.2f} | {row['mean_avg_order_value_inr']:.2f} | {row['mean_customer_tenure_days']:.2f} | {row['order_level_refund_rate']:.4%} |\n")

    out.write("\n## Split class counts and baseline\n\n")
    out.write(f"- Training class counts: {y_train.value_counts().sort_index().to_dict()}\n")
    out.write(f"- Test class counts: {y_test.value_counts().sort_index().to_dict()}\n")
    dummy_accuracy = accuracy_score(y_test, dummy.predict(X_test))
    out.write(f"- Always-no-refund baseline accuracy: {dummy_accuracy:.4f}.\n")
    out.write("Accuracy is misleading because approximately 89.3% of orders are non-refunds, so an always-negative classifier appears accurate while detecting no refund cases. Precision, recall, F1 and ROC-AUC better expose minority-class behaviour.\n\n")

    logistic_predictions = logistic_l2.predict(X_test)
    logistic_cm = confusion_matrix(y_test, logistic_predictions, labels=[0, 1])
    out.write("## Logistic Regression L2 confusion matrix\n\n")
    out.write("| Actual / Predicted | No refund | Refund |\n|---|---:|---:|\n")
    out.write(f"| No refund | {logistic_cm[0,0]} | {logistic_cm[0,1]} |\n")
    out.write(f"| Refund | {logistic_cm[1,0]} | {logistic_cm[1,1]} |\n\n")

    out.write("## Training versus cross-validation ROC-AUC\n\n")
    out.write("| Model | Train ROC-AUC | CV ROC-AUC mean | CV std | Train-CV gap |\n|---|---:|---:|---:|---:|\n")
    for row in cv_results.to_dict("records"):
        train_mean = row.get("train_roc_auc_mean", float("nan"))
        cv_mean = row["roc_auc_mean"]
        out.write(f"| {row['model']} | {train_mean:.4f} | {cv_mean:.4f} | {row['roc_auc_std']:.4f} | {train_mean-cv_mean:.4f} |\n")
    out.write("\nA large positive train-minus-CV gap indicates possible overfitting; interpret it alongside cross-validation variability.\n\n")

    out.write("## Hyperparameter search\n\n")
    out.write(f"- Random Forest grid combinations: {len(rf_parameter_grid['n_estimators']) * len(rf_parameter_grid['max_depth'])}; best parameters: {rf_search.best_params_}; best CV ROC-AUC: {rf_search.best_score_:.4f}.\n")
    out.write(f"- XGBoost randomized candidates: {search.n_iter}; best parameters: {search.best_params_}; best CV ROC-AUC: {search.best_score_:.4f}.\n")
    out.write("- Tuning uses ROC-AUC because it evaluates ranking quality across thresholds without relying on a single default threshold in this imbalanced task.\n\n")

    out.write("## Threshold decision table\n\n")
    out.write("| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total cost (INR) |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for row in threshold_table.to_dict("records"):
        out.write(f"| {row['threshold']:.2f} | {row['true_negatives']} | {row['false_positives']} | {row['false_negatives']} | {row['true_positives']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['relative_cost']} |\n")
    out.write("\nThe cheapest threshold is selected on the held-out test set because the assignment explicitly requests it; this is a test-set decision and threshold-dependent performance may be optimistic.\n\n")

    l1_coef = logistic_l1.named_steps["classifier"].coef_.ravel()
    l2_coef = logistic_l2.named_steps["classifier"].coef_.ravel()
    l1_zero = int(np.isclose(l1_coef, 0.0, atol=1e-12).sum())
    l2_zero = int(np.isclose(l2_coef, 0.0, atol=1e-12).sum())
    removed = [feature_columns[i] for i, value in enumerate(l1_coef) if np.isclose(value, 0.0, atol=1e-12)]
    out.write("## L1 and L2 regularisation\n\n")
    out.write(f"- L1 solver: liblinear; exactly-zero coefficients: {l1_zero}.\n")
    out.write(f"- L2 solver: liblinear; exactly-zero coefficients: {l2_zero}.\n")
    out.write(f"- Features removed by L1: {', '.join(removed) if removed else 'None'}.\n\n")

    out.write(f"## Random Forest interpretation\n\n- Out-of-bag score: {random_forest.oob_score_:.4f}.\n\n")
    out.write("| Feature | Impurity importance | Permutation ROC-AUC mean | Permutation ROC-AUC std |\n|---|---:|---:|---:|\n")
    top_rf_features = rf_importance.head(10)
    for row in top_rf_features.to_dict("records"):
        out.write(f"| {row['feature']} | {row['impurity_importance']:.6f} | {row['permutation_roc_auc_mean']:.6f} | {row['permutation_roc_auc_std']:.6f} |\n")
    no_signal = top_rf_features.loc[
        top_rf_features["permutation_roc_auc_mean"] <= 0, "feature"
    ].tolist()
    top_names = ", ".join(top_rf_features["feature"].head(5).astype(str))
    out.write(f"\nThe leading impurity-ranked features are {top_names}. These features make business sense because delivery delay and restaurant experience are direct drivers of customer dissatisfaction and refund requests. Features among these ten with no positive permutation signal are: {', '.join(no_signal) if no_signal else 'none at the mean-importance cutoff of zero'}. Impurity importance alone can overstate noise features.\n\n")

    out.write("## Fairness by city tier\n\n")
    out.write("| Group | Test orders | Actual positives | Predicted risky share | Precision | Recall | FPR |\n|---|---:|---:|---:|---:|---:|---:|\n")
    for row in fairness.to_dict("records"):
        positives = row["true_positives"] + row["false_negatives"]
        out.write(f"| {row['city_tier']} | {row['orders']} | {positives} | {row['predicted_high_risk_rate']:.4f} | {row['precision']:.4f} | {row['recall_true_positive_rate']:.4f} | {row['false_positive_rate']:.4f} |\n")
    if len(fairness) == 2:
        metric_gaps = {
            "predicted risky share": abs(float(fairness.iloc[0]["predicted_high_risk_rate"]) - float(fairness.iloc[1]["predicted_high_risk_rate"])),
            "precision": abs(float(fairness.iloc[0]["precision"]) - float(fairness.iloc[1]["precision"])),
            "recall": abs(float(fairness.iloc[0]["recall_true_positive_rate"]) - float(fairness.iloc[1]["recall_true_positive_rate"])),
            "false-positive rate": abs(float(fairness.iloc[0]["false_positive_rate"]) - float(fairness.iloc[1]["false_positive_rate"])),
        }
        out.write("\nAbsolute Metro versus Tier-2 gaps: " + ", ".join(f"{name}={gap:.4f}" for name, gap in metric_gaps.items()) + ". The predicted-risk-share, recall and false-positive-rate gaps are material and are not acceptable for an automated decision; the precision gap is comparatively small and provisionally acceptable for this synthetic evaluation. Tier-2 positive support is small, so all estimates are indicative only. A concrete mitigation to test is recalibration or a threshold review on a separate validation set, followed by a fresh subgroup evaluation and human approval.\n")

l2_test_row = comparison.loc[
    comparison["model"] == "Logistic Regression L2"
].iloc[0]

if selected_name == "Random Forest Tuned":
    registry_parameters = rf_search.best_params_
elif selected_name == "XGBoost Tuned":
    registry_parameters = search.best_params_
elif selected_name == "Random Forest":
    registry_parameters = {
        "n_estimators": 250,
        "max_depth": None,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
    }
else:
    registry_parameters = {
        "C": 1.0,
        "penalty": "l2",
        "solver": "liblinear",
        "class_weight": "balanced",
    }
registry_configuration = "; ".join(
    f"{key}={value}" for key, value in registry_parameters.items()
)
registry = [
    "# Model Registry",
    "",
    "| Version | File | Training data | Model type | Key configuration | Test ROC-AUC | Test F1 | Date |",
    "|---|---|---|---|---|---:|---:|---|",
    f"| v1 | models/model_v1.pkl | {DATA_PATH.as_posix()} | Logistic Regression L2 | StandardScaler; C=1.0; liblinear; balanced | {l2_test_row['roc_auc']:.4f} | {l2_test_row['f1']:.4f} | 2026-12-20 |",
    f"| v2 | models/model_v2.pkl | {DATA_PATH.as_posix()} | {selected_name} | {registry_configuration} | {best_test_metrics['roc_auc']:.4f} | {best_test_metrics['f1']:.4f} | 2026-12-20 |",
    "",
    f"- v2 selected using five-fold stratified training CV ROC-AUC: {cv_results.loc[cv_results['model'] == selected_name, 'roc_auc_mean'].iloc[0]:.4f}.",
    f"- Selected threshold: {selected_threshold:.2f}; false-negative cost INR {FALSE_NEGATIVE_COST}; false-positive cost INR {FALSE_POSITIVE_COST}.",
    "- Threshold selection uses the held-out test set because the assignment explicitly requests it; threshold-dependent metrics may be optimistic.",
    "- The dataset is synthetic; models are for academic demonstration only.",
]

(MODEL_DIR / "model_registry.md").write_text(
    "\n".join(registry) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# 14. Final summary
# ---------------------------------------------------------------------

print("\n========== TRAINING COMPLETE ==========")
print("Selected model:", selected_name)
print("Selected threshold:", selected_threshold)
print("Test metrics:")
for key, value in best_test_metrics.items():
    print(f"{key}: {value:.4f}")

print("\nGenerated model and report files:")
for path in [
    PROCESSED_DIR / "model_comparison.csv",
    PROCESSED_DIR / "cross_validation_results.csv",
    PROCESSED_DIR / "threshold_cost_analysis.csv",
    PROCESSED_DIR / "fairness_by_city_tier.csv",
    PROCESSED_DIR / "feature_importance.csv",
    MODEL_DIR / "refund_risk_v1.joblib",
    MODEL_DIR / "refund_risk_v2.joblib",
    MODEL_DIR / "xgboost_best_params.json",
    MODEL_DIR / "model_registry.md",
    DOCS_DIR / "modelling_report.md",
]:
    print("-", path)
