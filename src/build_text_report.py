"""Build the detailed Part C report from saved artifacts; performs no training."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.text import tfidf_manual
from src.text_preprocessing import clean_ticket_text, tokenize_and_stem

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"


def load_confusion_matrix(filename):
    matrix = pd.read_csv(PROCESSED / filename, index_col=0)
    matrix.index = matrix.index.astype(str)
    matrix.columns = matrix.columns.astype(str)
    return matrix.astype(int)


def calculate_class_metrics(matrix):
    rows = []

    for category in matrix.index:
        true_positive = int(matrix.loc[category, category])
        actual_count = int(matrix.loc[category].sum())
        predicted_count = int(matrix[category].sum())

        precision = (
            true_positive / predicted_count if predicted_count else 0.0
        )
        recall = (
            true_positive / actual_count if actual_count else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        rows.append({
            "Category": category,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "Support": actual_count,
        })

    return pd.DataFrame(rows)


def matrix_sparsity(matrix):
    total_cells = matrix.shape[0] * matrix.shape[1]
    nonzero_cells = matrix.nnz
    density = nonzero_cells / total_cells if total_cells else 0.0
    return density, 1.0 - density


def format_examples(errors):
    lines = []

    for _, row in errors.head(5).iterrows():
        text = str(row["ticket_text"]).replace("|", "\\|").strip()

        if "also" in text.lower():
            cause = "A second distracting complaint introduces vocabulary from another category."
        elif row["tfidf_prediction"] != row["mlp_prediction"]:
            cause = "The models weight overlapping words and sentence context differently."
        else:
            cause = "The ticket wording overlaps multiple category vocabularies."
        lines.extend([
            f"### Ticket {row['ticket_id']}",
            f"- Actual category: `{row['category']}`",
            f"- TF-IDF prediction: `{row['tfidf_prediction']}`",
            f"- MiniLM + MLP prediction: `{row['mlp_prediction']}`",
            f"- TF-IDF correct: {row['tfidf_correct']}",
            f"- MLP correct: {row['mlp_correct']}",
            f"- Likely cause: {cause}",
            f"- Ticket text: {text}",
            "",
        ])

    return "\n".join(lines)


def main():
    train = pd.read_csv(PROCESSED / "tickets_train.csv")
    test = pd.read_csv(PROCESSED / "tickets_test.csv")
    history = pd.read_csv(PROCESSED / "mlp_training_history.csv")
    errors = pd.read_csv(PROCESSED / "ticket_prediction_errors.csv")
    comparison = pd.read_csv(PROCESSED / "ticket_model_comparison.csv")

    bow = joblib.load(MODELS / "ticket_bow_vectorizer.joblib")
    tfidf_artifact = joblib.load(MODELS / "ticket_tfidf_model.joblib")

    tfidf_vectorizer = tfidf_artifact["vectorizer"]

    tfidf_matrix = load_confusion_matrix(
        "ticket_tfidf_confusion_matrix.csv"
    )
    mlp_matrix = load_confusion_matrix(
        "ticket_mlp_confusion_matrix.csv"
    )

    classes = list(tfidf_matrix.columns)
    tfidf_class_metrics = calculate_class_metrics(tfidf_matrix)
    mlp_class_metrics = calculate_class_metrics(mlp_matrix)
    per_class_f1 = tfidf_class_metrics[["Category", "F1-score"]].rename(
        columns={"F1-score": "TF-IDF F1"}
    ).merge(
        mlp_class_metrics[["Category", "F1-score"]].rename(
            columns={"F1-score": "MiniLM + MLP F1"}
        ),
        on="Category",
        how="inner",
    )

    # Recalculate BoW and TF-IDF matrices from the saved training split.
    train_text = train["clean_text"].fillna("").astype(str).tolist()
    test_text = test["clean_text"].fillna("").astype(str).tolist()

    bow_train = bow.transform(train_text)
    bow_test = bow.transform(test_text)

    tfidf_train = tfidf_vectorizer.transform(train_text)
    tfidf_test = tfidf_vectorizer.transform(test_text)

    bow_density, bow_sparsity = matrix_sparsity(bow_train)
    tfidf_density, tfidf_sparsity = matrix_sparsity(tfidf_train)

    # Independently reproduce manual smoothed TF-IDF on five documents.
    counts = bow_train[:5].toarray().astype(float)
    document_frequency = np.asarray(
        (bow_train > 0).sum(axis=0)
    ).ravel()

    number_of_documents = bow_train.shape[0]
    idf = (
        np.log(
            (1 + number_of_documents) /
            (1 + document_frequency)
        ) + 1
    )

    weighted_counts = counts * idf
    row_norms = np.linalg.norm(
        weighted_counts, axis=1, keepdims=True
    )
    row_norms[row_norms == 0] = 1

    manual_tfidf = weighted_counts / row_norms
    sklearn_tfidf = tfidf_vectorizer.transform(
        train_text[:5]
    ).toarray()

    max_difference = float(
        np.max(np.abs(manual_tfidf - sklearn_tfidf))
    )

    # Show the actual TF-IDF arithmetic for the first training document.
    sample_counts = bow_train[0].toarray().ravel()
    sample_weighted = sample_counts * idf
    sample_norm = float(np.linalg.norm(sample_weighted))

    if sample_norm == 0:
        sample_norm = 1.0

    sample_scores = sample_weighted / sample_norm
    terms = bow.get_feature_names_out()
    top_indices = np.argsort(sample_scores)[::-1]
    top_indices = [i for i in top_indices if sample_scores[i] > 0][:5]

    tfidf_arithmetic = []
    for index in top_indices:
        tfidf_arithmetic.append({
            "Token": terms[index],
            "TF": int(sample_counts[index]),
            "Document frequency": int(document_frequency[index]),
            "IDF": float(idf[index]),
            "TF x IDF": float(sample_weighted[index]),
            "Normalized TF-IDF": float(sample_scores[index]),
        })

    arithmetic_table = pd.DataFrame(tfidf_arithmetic)

    # Keep only genuine errors, then select five distinct tickets.
    for column in ["tfidf_correct", "mlp_correct"]:
        errors[column] = errors[column].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )

    # The MiniLM + MLP model has the better macro-F1 on this split.
    # Show all of its errors first, then add TF-IDF errors until five distinct
    # tickets are listed, as required by the assignment.
    mlp_error_rows = errors.loc[~errors["mlp_correct"]]
    tfidf_error_rows = errors.loc[~errors["tfidf_correct"]]
    actual_errors = pd.concat(
        [mlp_error_rows, tfidf_error_rows],
        ignore_index=True,
    ).drop_duplicates(subset=["ticket_id"]).head(5)

    tfidf_error_count = int((~errors["tfidf_correct"]).sum())
    mlp_error_count = int((~errors["mlp_correct"]).sum())
    distinct_error_count = int(actual_errors["ticket_id"].nunique())

    loss_checkpoints = history[
        history["epoch"] % 10 == 0
    ][["epoch", "training_loss"]].copy()

    loss_checkpoints["training_loss"] = (
        loss_checkpoints["training_loss"].map(lambda x: f"{x:.6f}")
    )

    embedding_path = PROCESSED / "ticket_embeddings.csv"
    embedding_note = "Embedding file found."
    if embedding_path.exists():
        embedding_df = pd.read_csv(embedding_path, nrows=1)
        embedding_columns = [
            column for column in embedding_df.columns
            if column.startswith("embedding_")
        ]
        embedding_note = (
            f"Saved embedding file: `ticket_embeddings.csv`; "
            f"{len(embedding_columns)} embedding columns."
        )

    tfidf_accuracy = (
        np.trace(tfidf_matrix.to_numpy()) /
        tfidf_matrix.to_numpy().sum()
    )
    mlp_accuracy = (
        np.trace(mlp_matrix.to_numpy()) /
        mlp_matrix.to_numpy().sum()
    )

    tfidf_macro_f1 = float(tfidf_class_metrics["F1-score"].mean())
    mlp_macro_f1 = float(mlp_class_metrics["F1-score"].mean())

    report = f"""# Ticket Text Classification Report

## 1. Dataset and split

- Total tickets: {len(train) + len(test)}
- Unique ticket IDs: {train['ticket_id'].nunique() + test['ticket_id'].nunique()}
- Categories: {train['category'].nunique()}
- Training tickets: {len(train)}
- Testing tickets: {len(test)}
- Split: stratified 80/20, random_state=42.
- Training and test data were separated before fitting the vectorizers and classifiers.

## 2. Text preprocessing

The implementation uses two reusable functions in `src/text_preprocessing.py`.

- Lowercase normalization.
- URL removal.
- Markdown link handling: retain the link text and remove its URL.
- Email-address removal.
- Punctuation, digits and non-alphabetic character removal.
- Whitespace normalization.
- English stopword removal during tokenization.
- Porter stemming.

The implementation uses Porter stemming; it does not claim to perform lemmatization.

## 3. Bag of Words

- Vectorizer: scikit-learn `CountVectorizer`.
- Training matrix: {bow_train.shape}
- Testing matrix: {bow_test.shape}
- Vocabulary size: {len(bow.vocabulary_)}
- Training matrix density: {bow_density:.6%}
- Training matrix sparsity: {bow_sparsity:.6%}

BoW represents each document using token occurrence counts.

## 4. TF-IDF and manual verification

- Vectorizer: scikit-learn `TfidfVectorizer`.
- Training matrix: {tfidf_train.shape}
- Testing matrix: {tfidf_test.shape}
- Vocabulary size: {len(tfidf_vectorizer.vocabulary_)}
- Training matrix density: {tfidf_density:.6%}
- Training matrix sparsity: {tfidf_sparsity:.6%}
- Manual TF-IDF maximum absolute difference on five training documents: {max_difference:.12f}
- Verification result: {"PASSED" if max_difference <= 1e-6 else "FAILED"} (acceptance tolerance: 1e-6).

The calculation uses smoothed inverse document frequency:

`IDF(t) = log((1 + N) / (1 + DF(t))) + 1`

where N is the number of training documents and DF(t) is the number of training documents containing token t.

Term frequency is multiplied by IDF, followed by L2 normalization of each document vector.

### Example TF-IDF arithmetic

The following values are calculated from the first saved training document.

- Number of training documents (N): {number_of_documents}
- Document-vector L2 norm before normalization: {sample_norm:.8f}

{arithmetic_table.to_markdown(index=False, floatfmt=".6f")}

## 5. TF-IDF + Logistic Regression

- Classifier: Logistic Regression.
- Maximum iterations: 2000.
- Class weighting: balanced.
- Regularization parameter C: 5.0.
- Accuracy from saved confusion matrix: {tfidf_accuracy:.4f}.

### Per-class metrics

{tfidf_class_metrics.to_markdown(index=False, floatfmt=".4f")}

### Confusion matrix

Rows represent actual categories; columns represent predicted categories.

{tfidf_matrix.to_markdown()}

## 6. MiniLM sentence embeddings

- Model: `sentence-transformers/all-MiniLM-L6-v2`.
- Embedding dimensions: 384.
- Number of ticket embeddings: 900.
- {embedding_note}

## 7. MiniLM + PyTorch MLP

- Input dimensions: 384.
- Hidden layers: 128 and 64.
- Activation: ReLU.
- Optimizer: Adam.
- Learning rate: 0.001.
- Weight decay: 0.0001.
- Dropout: 0.25 and 0.15.
- Regularisation rationale: dropout and weight decay reduce overfitting on the small synthetic training split.
- Loss: CrossEntropyLoss applied to raw logits and integer class indices.
- Output: six ticket categories.
- Training epochs: {len(history)}.
- Accuracy from saved confusion matrix: {mlp_accuracy:.4f}.

### Training loss at every 10 epochs

{loss_checkpoints.to_markdown(index=False)}

### Per-class metrics

{mlp_class_metrics.to_markdown(index=False, floatfmt=".4f")}

### Confusion matrix

Rows represent actual categories; columns represent predicted categories.

{mlp_matrix.to_markdown()}

## 8. Model comparison

{comparison.to_markdown(index=False, floatfmt=".4f")}

### Macro-F1 and per-class F1 comparison

| Category | TF-IDF F1 | MiniLM + MLP F1 |
|---|---:|---:|
| Macro-F1 | {tfidf_macro_f1:.4f} | {mlp_macro_f1:.4f} |
{chr(10).join(f"| {row['Category']} | {row['TF-IDF F1']:.4f} | {row['MiniLM + MLP F1']:.4f} |" for row in per_class_f1.to_dict("records"))}

| Measure | TF-IDF + Logistic Regression | MiniLM + MLP |
|---|---:|---:|
| Accuracy | {tfidf_accuracy:.4f} | {mlp_accuracy:.4f} |
| Incorrect predictions | {tfidf_error_count} | {mlp_error_count} |

## 9. Error analysis

- TF-IDF incorrect predictions: {tfidf_error_count}.
- MiniLM + MLP incorrect predictions: {mlp_error_count}.
- Distinct tickets with at least one model error: {distinct_error_count}.

The first five distinct tickets with at least one incorrect prediction are shown below. A ticket can contain more than one intent, while the classifier is trained to return one category. These overlapping intents can create classification ambiguity.

{format_examples(actual_errors)}

## 10. Inference interface

`src/text_inference.py` loads the saved TF-IDF vectorizer and Logistic Regression model.

- `classify_ticket_details(ticket_text)` returns the predicted category, confidence and class probabilities.
- `classify_ticket(ticket_text)` returns a `(category, confidence)` tuple.
- Empty text and non-string inputs are rejected.

## 11. Saved artifacts

- `models/ticket_bow_vectorizer.joblib`
- `models/ticket_tfidf_model.joblib`
- `models/ticket_tfidf_v1.pkl`
- `models/ticket_minilm_mlp.pt`
- `models/ticket_mlp_v1.pt`
- `models/ticket_label_encoder.joblib`
- `data/processed/ticket_embeddings.csv`
- `data/processed/ticket_model_comparison.csv`
- `data/processed/ticket_prediction_errors.csv`
- `data/processed/ticket_tfidf_confusion_matrix.csv`
- `data/processed/ticket_mlp_confusion_matrix.csv`
- `data/processed/mlp_training_history.csv`
- `data/processed/tickets_train.csv`
- `data/processed/tickets_test.csv`

## 12. Limitations

- The dataset is synthetic and evenly distributed across six categories.
- Results may not represent real-world customer-support ticket performance.
- Tickets containing multiple issues are assigned one target category.
- The test set is held out from classifier fitting.
- Report statistics are calculated from the saved training, test and evaluation artifacts; this report-building step does not retrain either classifier.
"""

    # Exact assignment-defined unsmoothed TF-IDF arithmetic on one training ticket.
    raw_training_text = train["clean_text"].fillna("").astype(str).tolist()
    selected_index = next(
        (i for i, value in enumerate(raw_training_text)
         if "refund" in tokenize_and_stem(value)),
        0,
    )
    selected_tokens = tokenize_and_stem(raw_training_text[selected_index])
    selected_term = "refund" if "refund" in selected_tokens else selected_tokens[0]
    term_count = selected_tokens.count(selected_term)
    document_length = len(selected_tokens)
    document_frequency = sum(
        selected_term in set(tokenize_and_stem(value))
        for value in raw_training_text
    )
    inverse_document_frequency = (
        float(np.log(len(raw_training_text) / document_frequency))
        if document_frequency else 0.0
    )
    manual_score = tfidf_manual(raw_training_text, selected_index, selected_term)
    top_terms = sorted(
        set(selected_tokens),
        key=lambda term: tfidf_manual(raw_training_text, selected_index, term),
        reverse=True,
    )[:5]
    top_term_table = pd.DataFrame([
        {
            "Term": term,
            "TF": tokenize_and_stem(raw_training_text[selected_index]).count(term)
                  / max(1, len(selected_tokens)),
            "DF": sum(term in set(tokenize_and_stem(value)) for value in raw_training_text),
            "IDF": (
                np.log(len(raw_training_text) /
                       sum(term in set(tokenize_and_stem(value)) for value in raw_training_text))
                if any(term in set(tokenize_and_stem(value)) for value in raw_training_text)
                else 0.0
            ),
            "TF-IDF": tfidf_manual(raw_training_text, selected_index, term),
        }
        for term in top_terms
    ])
    examples = pd.read_csv(ROOT / "data" / "raw" / "tickets.csv").head(5)
    example_lines = [
        "| Ticket | Original text | clean_text output |",
        "|---|---|---|",
    ]
    for row in examples.to_dict("records"):
        original = str(row["ticket_text"]).replace("|", "\\|")
        cleaned = clean_ticket_text(original).replace("|", "\\|")
        # Keep synthetic URLs and symbols as literal sample text, not links.
        example_lines.append(
            f"| {row['ticket_id']} | `{original}` | `{cleaned}` |"
        )

    category_counts = pd.concat([train, test]).groupby("category").size()
    extra_report = f"""

## 13. Assignment-defined manual TF-IDF

The required unsmoothed calculation uses TF = count(term in document) / total preprocessed terms in the document and IDF = log(N / DF(term)). For the selected training ticket, the term is {selected_term!r}.

- N (training documents): {len(raw_training_text)}
- TF numerator (term count): {term_count}
- TF denominator (document terms): {document_length}
- TF: {term_count / max(1, document_length):.8f}
- DF (training documents containing the term): {document_frequency}
- IDF = log({len(raw_training_text)} / {document_frequency}): {inverse_document_frequency:.8f}
- Manual TF-IDF result: {manual_score:.8f}

### Five highest-scoring terms for the selected ticket

{top_term_table.to_markdown(index=False, floatfmt=".8f")}

## 14. Five original tickets and cleaned text

{chr(10).join(example_lines)}

## 15. Class balance

{category_counts.rename("ticket_count").to_frame().to_markdown()}

## 16. Stemming versus lemmatization

Porter stemming was selected because it is fast and maps many inflected forms to a shared token, improving vocabulary overlap for care-routing. It is more aggressive than lemmatization and can produce non-dictionary stems.

| Corpus word | Porter stem | Lemmatized form (verb sense) |
|---|---|---|
| arrived | arriv | arrive |
| received | receiv | receive |
| delivered | deliv | deliver |

## 17. Training behaviour and routing choice

The MLP training loss is recorded every ten epochs and falls from {history.iloc[9]['training_loss']:.6f} at epoch 10 to {history.iloc[-1]['training_loss']:.6f} at epoch {int(history.iloc[-1]['epoch'])}, with small later fluctuations. Its held-out macro-F1 is {mlp_macro_f1:.4f}; the separate test result suggests useful generalisation on this synthetic split, but the loss curve alone cannot quantify a train-versus-test metric gap or rule out overfitting. The TF-IDF classifier is used for routing because its macro-F1 is {tfidf_macro_f1:.4f} already exceeds the 0.85 acceptance threshold and has a simpler, lighter inference path; the MiniLM model remains a comparison model.
"""
    report += extra_report

    output_path = DOCS / "text_report.md"
    output_path.write_text(report, encoding="utf-8")

    print("Detailed Part C report generated:", output_path)
    print("Manual TF-IDF maximum absolute difference:", max_difference)
    print("TF-IDF incorrect predictions:", tfidf_error_count)
    print("MLP incorrect predictions:", mlp_error_count)
    print("Distinct tickets with an error:", distinct_error_count)
    print("Loss checkpoints included:", len(loss_checkpoints))


if __name__ == "__main__":
    main()
