"""Refresh README result tables from the committed evaluation outputs."""

from pathlib import Path
import pickle
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DATA = ROOT / "data" / "processed"


def main():
    model = pd.read_csv(DATA / "model_comparison.csv")
    cv = pd.read_csv(DATA / "cross_validation_results.csv")
    text = pd.read_csv(DATA / "ticket_model_comparison.csv")
    retrieval = pd.read_csv(DATA / "policy_retrieval_eval.csv")
    agent = pd.read_csv(DATA / "agent_evaluation.csv")
    fairness = pd.read_csv(DATA / "fairness_by_city_tier.csv")
    threshold_cost = pd.read_csv(DATA / "threshold_cost_analysis.csv")
    answer_eval = pd.read_csv(DATA / "rag_answer_eval.csv")

    with (ROOT / "models" / "model_v2.pkl").open("rb") as file:
        model_bundle = pickle.load(file)
    champion_name = model_bundle.get("selected_model_name", "XGBoost Tuned")
    champion = model.loc[model["model"] == champion_name].iloc[0]
    champion_cv = cv.loc[cv["model"] == champion_name].iloc[0]
    tfidf = text.loc[text["model"].str.contains("TF-IDF", case=False)].iloc[0]
    mlp = text.loc[text["model"].str.contains("MiniLM", case=False)].iloc[0]

    section_hit1 = int(retrieval["section_hit1"].sum())
    section_hit3 = int(retrieval["section_hit3"].sum())
    fixed_hit1 = int(retrieval["fixed_hit1"].sum())
    fixed_hit3 = int(retrieval["fixed_hit3"].sum())
    keyword_hit1 = int(retrieval["keyword_hit1"].sum())
    keyword_hit3 = int(retrieval["keyword_hit3"].sum())

    in_scope = answer_eval.loc[answer_eval["question_type"] == "in_scope"]
    out_scope = answer_eval.loc[answer_eval["question_type"] == "out_of_scope"]
    passed_agent = int(agent["passed"].astype(str).str.lower().isin(["true", "1", "yes"]).sum())

    results = [
        "| Part | Model or method | Metric | Result |",
        "|---|---|---|---:|",
        f"| B | {champion_name} (v2) | Five-fold training CV ROC-AUC | {champion_cv['roc_auc_mean']:.4f} ± {champion_cv['roc_auc_std']:.4f} |",
        f"| B | {champion_name} (v2) | Test ROC-AUC | {champion['roc_auc']:.4f} |",
        f"| B | {champion_name} (v2) | Test PR-AUC | {champion['average_precision']:.4f} |",
        f"| B | {champion_name} (v2) | Test F1 | {champion['f1']:.4f} |",
        f"| C | TF-IDF + Logistic Regression | Test macro-F1 | {tfidf['macro_f1']:.4f} |",
        f"| C | MiniLM + PyTorch MLP | Test macro-F1 | {mlp['macro_f1']:.4f} |",
        f"| D | Section semantic retrieval | Hit@1 / Hit@3 | {section_hit1}/12 / {section_hit3}/12 |",
        f"| D | Fixed-size semantic retrieval | Hit@1 / Hit@3 | {fixed_hit1}/12 / {fixed_hit3}/12 |",
        f"| D | Keyword baseline | Hit@1 / Hit@3 | {keyword_hit1}/12 / {keyword_hit3}/12 |",
        f"| D | Cosine answer evaluation | Correct in-scope / refused out-of-scope | {int(in_scope['correct'].sum())}/12 / {int(out_scope['refused'].sum())}/3 |",
        f"| E | Curated agent scenarios | Passed | {passed_agent}/{len(agent)} |",
    ]

    readme = README.read_text(encoding="utf-8")
    start = readme.index("## Results summary")
    end = readme.index("\n\nDetailed metric tables", start)
    replacement = (
        "## Results summary\n\n"
        "The values below are regenerated from the committed evaluation CSVs. "
        "They are synthetic held-out assignment results, not estimates of live Swiggy performance.\n\n"
        + "\n".join(results)
    )
    readme = readme[:start] + replacement + readme[end:]

    selected_threshold_row = threshold_cost.loc[threshold_cost["relative_cost"].idxmin()]
    model_card_metrics = (
        f"**Model and metrics:** {champion_name} v2, selected by five-fold stratified training CV "
        f"ROC-AUC ({champion_cv['roc_auc_mean']:.4f} ± {champion_cv['roc_auc_std']:.4f}). "
        f"Held-out test ROC-AUC is {champion['roc_auc']:.4f}, PR-AUC "
        f"{champion['average_precision']:.4f} and F1 {champion['f1']:.4f} at threshold "
        f"{selected_threshold_row['threshold']:.2f}. Threshold selection uses the test set as "
        "explicitly required by the assignment; threshold-dependent metrics are therefore optimistic "
        "and a separate validation set is needed before operational use."
    )
    metrics_start = readme.index("**Model and metrics:**")
    metrics_end = readme.index("\n\n**Fairness findings:**", metrics_start)
    readme = readme[:metrics_start] + model_card_metrics + readme[metrics_end:]

    fairness_rows = {row["city_tier"]: row for row in fairness.to_dict("records")}
    if {"Metro", "Tier-2"}.issubset(fairness_rows):
        metro, tier2 = fairness_rows["Metro"], fairness_rows["Tier-2"]
        positives_metro = int(metro["true_positives"] + metro["false_negatives"])
        positives_tier2 = int(tier2["true_positives"] + tier2["false_negatives"])
        fairness_text = (
            f"**Fairness findings:** On the held-out test split, Metro has {int(metro['orders'])} orders "
            f"and {positives_metro} positive cases; Tier-2 has {int(tier2['orders'])} orders "
            f"and {positives_tier2} positive cases. Predicted-high-risk shares are "
            f"{metro['predicted_high_risk_rate']:.2%} and {tier2['predicted_high_risk_rate']:.2%}; "
            f"precision is {metro['precision']:.2%} and {tier2['precision']:.2%}; "
            f"recall is {metro['recall_true_positive_rate']:.2%} and {tier2['recall_true_positive_rate']:.2%}. "
            f"Absolute gaps are {abs(metro['predicted_high_risk_rate']-tier2['predicted_high_risk_rate']):.2%} "
            f"for predicted-risk share, {abs(metro['precision']-tier2['precision']):.2%} for precision, "
            f"and {abs(metro['recall_true_positive_rate']-tier2['recall_true_positive_rate']):.2%} for recall. "
            "The predicted-risk-share and recall gaps are material and not acceptable for automated decisions; "
            "the precision gap is comparatively small. Tier-2 positive support is small, so these estimates are indicative only."
        )
        fair_start = readme.index("**Fairness findings:**")
        fair_end = readme.index("\n\n**Known limitations:**", fair_start)
        readme = readme[:fair_start] + fairness_text + readme[fair_end:]

    README.write_text(readme, encoding="utf-8")
    print("README results summary and fairness findings refreshed from generated CSVs.")


if __name__ == "__main__":
    main()
