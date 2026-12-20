"""Ticket text preprocessing, TF-IDF classification and MiniLM neural network."""

from pathlib import Path
import re
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
    ENGLISH_STOP_WORDS,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

from sentence_transformers import SentenceTransformer
from src.text_preprocessing import clean_ticket_text, tokenize_and_stem

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "tickets.csv"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

for folder in [PROCESSED, MODELS, DOCS]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
EPOCHS = 100
BATCH_SIZE = 32
MINILM_NAME = "sentence-transformers/all-MiniLM-L6-v2"

STOP_WORDS = set(ENGLISH_STOP_WORDS)
STEMMER = PorterStemmer()




def tfidf_manual(corpus, doc_index, term):
    """Return unsmoothed TF-IDF using TF=count/document terms and IDF=log(N/DF)."""
    documents = [tokenize_and_stem(str(document)) for document in corpus]
    if not isinstance(doc_index, int) or not 0 <= doc_index < len(documents):
        raise IndexError("doc_index is outside the corpus.")
    query_tokens = tokenize_and_stem(str(term))
    if len(query_tokens) != 1:
        raise ValueError("term must reduce to exactly one token.")
    token = query_tokens[0]
    document = documents[doc_index]
    term_frequency = document.count(token) / len(document) if document else 0.0
    document_frequency = sum(token in set(doc) for doc in documents)
    inverse_document_frequency = (
        float(np.log(len(documents) / document_frequency))
        if documents and document_frequency else 0.0
    )
    return float(term_frequency * inverse_document_frequency)


def clean_text(s):
    """Return the assignment-defined cleaned ticket string."""
    return clean_ticket_text(s)


def preprocess(s):
    """Return stop-word-removed Porter-stemmed tokens."""
    return tokenize_and_stem(clean_ticket_text(s))


def calculate_manual_tfidf(sample_count_matrix, reference_count_matrix):
    """Calculate smoothed TF-IDF manually using the full training corpus."""
    sample_counts = sample_count_matrix.toarray().astype(float)
    reference_counts = reference_count_matrix.toarray().astype(float)

    # Calculate IDF from the complete training corpus.
    n_documents = reference_counts.shape[0]
    document_frequency = np.count_nonzero(reference_counts > 0, axis=0)
    idf = np.log((1 + n_documents) / (1 + document_frequency)) + 1

    tfidf = sample_counts * idf
    row_norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    row_norms[row_norms == 0] = 1
    return tfidf / row_norms

def calculate_metrics(y_true, y_pred):
    """Return standard classification metrics."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


class TicketMLP(nn.Module):
    """Feed-forward neural network for MiniLM embeddings."""

    def __init__(self, input_size, number_of_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, number_of_classes),
        )

    def forward(self, x):
        return self.network(x)


def main():
    start_time = time.time()

    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Ticket dataset not found: {RAW_PATH}")

    print("=" * 65)
    print("PART C: TICKET TEXT CLASSIFICATION")
    print("=" * 65)

    tickets = pd.read_csv(RAW_PATH)

    required_columns = {"ticket_id", "order_id", "ticket_text", "category"}
    missing = required_columns - set(tickets.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if tickets[list(required_columns)].isnull().any().any():
        raise ValueError("Ticket dataset contains missing required values.")

    tickets = tickets.drop_duplicates(subset=["ticket_id"]).copy()
    tickets["clean_text"] = tickets["ticket_text"].apply(clean_ticket_text)

    print("\nDataset shape:", tickets.shape)
    print("Unique tickets:", tickets["ticket_id"].nunique())
    print("\nCategory distribution:")
    print(tickets["category"].value_counts().to_string())

    # ---------------------------------------------------------
    # 1. Train/test split
    # ---------------------------------------------------------
    indices = np.arange(len(tickets))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=tickets["category"],
    )

    train_df = tickets.iloc[train_idx].copy()
    test_df = tickets.iloc[test_idx].copy()

    X_train_text = train_df["clean_text"].tolist()
    X_test_text = test_df["clean_text"].tolist()
    y_train = train_df["category"].to_numpy()
    y_test = test_df["category"].to_numpy()

    print("\nTraining tickets:", len(train_df))
    print("Testing tickets:", len(test_df))
    print("\nTraining category distribution:")
    print(train_df["category"].value_counts().to_string())

    train_df.to_csv(PROCESSED / "tickets_train.csv", index=False)
    test_df.to_csv(PROCESSED / "tickets_test.csv", index=False)

    # ---------------------------------------------------------
    # 2. Bag of Words
    # ---------------------------------------------------------
    print("\n========== BAG OF WORDS ==========")

    bow_vectorizer = CountVectorizer(
        tokenizer=tokenize_and_stem,
        token_pattern=None,
        lowercase=False,
        min_df=1,
    )

    bow_train = bow_vectorizer.fit_transform(X_train_text)
    bow_test = bow_vectorizer.transform(X_test_text)

    print("BoW training matrix:", bow_train.shape)
    print("BoW testing matrix:", bow_test.shape)
    print("BoW vocabulary size:", len(bow_vectorizer.vocabulary_))

    joblib.dump(
        bow_vectorizer,
        MODELS / "ticket_bow_vectorizer.joblib",
    )

    # ---------------------------------------------------------
    # 3. TF-IDF
    # ---------------------------------------------------------
    print("\n========== TF-IDF ==========")

    tfidf_vectorizer = TfidfVectorizer(
        tokenizer=tokenize_and_stem,
        token_pattern=None,
        lowercase=False,
        use_idf=True,
        smooth_idf=True,
        norm="l2",
        min_df=1,
    )

    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train_text)
    X_test_tfidf = tfidf_vectorizer.transform(X_test_text)

    print("TF-IDF training matrix:", X_train_tfidf.shape)
    print("TF-IDF testing matrix:", X_test_tfidf.shape)
    print("TF-IDF vocabulary size:", len(tfidf_vectorizer.vocabulary_))

    # ---------------------------------------------------------
    # 4. Manual TF-IDF verification
    # ---------------------------------------------------------
    print("\n========== MANUAL TF-IDF VERIFICATION ==========")

    manual_tfidf = calculate_manual_tfidf(
        bow_train[:5],
        bow_train,
    )

    sklearn_tfidf = tfidf_vectorizer.transform(
        X_train_text[:5]
    ).toarray()

    # The BoW and TF-IDF vocabularies should be identical.
    bow_features = bow_vectorizer.get_feature_names_out()
    tfidf_features = tfidf_vectorizer.get_feature_names_out()

    if not np.array_equal(bow_features, tfidf_features):
        raise ValueError("BoW and TF-IDF vocabularies differ.")

    max_difference = float(
        np.max(np.abs(manual_tfidf - sklearn_tfidf))
    )

    print("Manual TF-IDF shape:", manual_tfidf.shape)
    print("Maximum absolute difference:", max_difference)

    if max_difference > 1e-6:
        raise ValueError("Manual TF-IDF verification failed.")

    print("Manual TF-IDF verification PASSED.")

    # ---------------------------------------------------------
    # 5. TF-IDF + Logistic Regression
    # ---------------------------------------------------------
    print("\n========== TF-IDF LOGISTIC REGRESSION ==========")

    tfidf_model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        C=5.0,
    )

    tfidf_model.fit(X_train_tfidf, y_train)
    tfidf_predictions = tfidf_model.predict(X_test_tfidf)

    tfidf_metrics = calculate_metrics(y_test, tfidf_predictions)

    print("\nTF-IDF classification metrics:")
    print(json.dumps(tfidf_metrics, indent=4))

    print("\nTF-IDF classification report:")
    print(
        classification_report(
            y_test,
            tfidf_predictions,
            zero_division=0,
        )
    )

    joblib.dump(
        {
            "vectorizer": tfidf_vectorizer,
            "model": tfidf_model,
            "model_name": "TF-IDF Logistic Regression",
        },
        MODELS / "ticket_tfidf_model.joblib",
    )

    joblib.dump(
        {"vectorizer": tfidf_vectorizer, "model": tfidf_model, "model_name": "TF-IDF Logistic Regression"},
        MODELS / "ticket_tfidf_v1.pkl",
    )

    # ---------------------------------------------------------
    # 6. MiniLM sentence embeddings
    # ---------------------------------------------------------
    print("\n========== MINILM EMBEDDINGS ==========")

    print("Loading:", MINILM_NAME)
    print("The first run may download the pretrained model.")

    embedding_model = SentenceTransformer(MINILM_NAME)

    all_text = tickets["clean_text"].tolist()

    all_embeddings = embedding_model.encode(
        all_text,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )

    print("Embedding matrix shape:", all_embeddings.shape)

    if all_embeddings.shape[1] != 384:
        raise ValueError(
            f"Expected 384 embedding dimensions, got {all_embeddings.shape[1]}"
        )

    embedding_columns = [
        f"embedding_{i}" for i in range(all_embeddings.shape[1])
    ]

    embedding_df = pd.DataFrame(
        all_embeddings,
        columns=embedding_columns,
    )

    embedding_df.insert(0, "ticket_id", tickets["ticket_id"].values)
    embedding_df["category"] = tickets["category"].values

    embedding_df.to_csv(
        PROCESSED / "ticket_embeddings.csv",
        index=False,
    )

    train_embeddings = all_embeddings[train_idx]
    test_embeddings = all_embeddings[test_idx]

    # ---------------------------------------------------------
    # 7. PyTorch neural network
    # ---------------------------------------------------------
    print("\n========== PYTORCH MLP ==========")

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    X_train_tensor = torch.tensor(
        train_embeddings,
        dtype=torch.float32,
    )

    X_test_tensor = torch.tensor(
        test_embeddings,
        dtype=torch.float32,
    )

    y_train_tensor = torch.tensor(
        y_train_encoded,
        dtype=torch.long,
    )

    y_test_tensor = torch.tensor(
        y_test_encoded,
        dtype=torch.long,
    )

    device = torch.device("cpu")
    print("Training device:", device)

    mlp = TicketMLP(
        input_size=all_embeddings.shape[1],
        number_of_classes=len(label_encoder.classes_),
    ).to(device)

    optimizer = torch.optim.Adam(
        mlp.parameters(),
        lr=0.001,
        weight_decay=1e-4,
    )

    loss_function = nn.CrossEntropyLoss()

    train_dataset = torch.utils.data.TensorDataset(
        X_train_tensor,
        y_train_tensor,
    )

    generator = torch.Generator().manual_seed(RANDOM_STATE)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    history = []

    for epoch in range(EPOCHS):
        mlp.train()
        total_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = mlp(batch_x)
            loss = loss_function(logits, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_x)

        average_loss = total_loss / len(train_dataset)
        history.append({
            "epoch": epoch + 1,
            "training_loss": average_loss,
        })

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"- Training loss: {average_loss:.5f}"
            )

    pd.DataFrame(history).to_csv(
        PROCESSED / "mlp_training_history.csv",
        index=False,
    )

    mlp.eval()

    with torch.no_grad():
        logits = mlp(X_test_tensor.to(device))
        mlp_predictions_encoded = torch.argmax(
            logits,
            dim=1,
        ).cpu().numpy()

    mlp_predictions = label_encoder.inverse_transform(
        mlp_predictions_encoded
    )

    mlp_metrics = calculate_metrics(y_test, mlp_predictions)

    print("\nMiniLM + PyTorch MLP metrics:")
    print(json.dumps(mlp_metrics, indent=4))

    print("\nMLP classification report:")
    print(
        classification_report(
            y_test,
            mlp_predictions,
            zero_division=0,
        )
    )

    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "input_size": 384,
            "number_of_classes": len(label_encoder.classes_),
            "classes": label_encoder.classes_.tolist(),
            "epochs": EPOCHS,
        },
        MODELS / "ticket_minilm_mlp.pt",
    )
    torch.save(
        {"state_dict": mlp.state_dict(), "input_size": 384, "number_of_classes": len(label_encoder.classes_), "classes": label_encoder.classes_.tolist(), "epochs": EPOCHS},
        MODELS / "ticket_mlp_v1.pt",
    )

    joblib.dump(
        label_encoder,
        MODELS / "ticket_label_encoder.joblib",
    )

    # ---------------------------------------------------------
    # 8. Error analysis
    # ---------------------------------------------------------
    print("\n========== ERROR ANALYSIS ==========")

    errors = test_df[["ticket_id", "order_id", "ticket_text", "category"]].copy()
    errors["tfidf_prediction"] = tfidf_predictions
    errors["mlp_prediction"] = mlp_predictions

    errors["tfidf_correct"] = (
        errors["category"] == errors["tfidf_prediction"]
    )

    errors["mlp_correct"] = (
        errors["category"] == errors["mlp_prediction"]
    )

    errors.to_csv(
        PROCESSED / "ticket_prediction_errors.csv",
        index=False,
    )

    tfidf_errors = errors.loc[~errors["tfidf_correct"]]
    mlp_errors = errors.loc[~errors["mlp_correct"]]

    print("TF-IDF errors:", len(tfidf_errors))
    print("MLP errors:", len(mlp_errors))

    confusion = pd.DataFrame(
        confusion_matrix(
            y_test,
            tfidf_predictions,
            labels=label_encoder.classes_,
        ),
        index=label_encoder.classes_,
        columns=label_encoder.classes_,
    )

    confusion.to_csv(
        PROCESSED / "ticket_tfidf_confusion_matrix.csv"
    )

    mlp_confusion = pd.DataFrame(
        confusion_matrix(
            y_test,
            mlp_predictions,
            labels=label_encoder.classes_,
        ),
        index=label_encoder.classes_,
        columns=label_encoder.classes_,
    )

    mlp_confusion.to_csv(
        PROCESSED / "ticket_mlp_confusion_matrix.csv"
    )

    # ---------------------------------------------------------
    # 9. Save evaluation metrics and report
    # ---------------------------------------------------------
    comparison = pd.DataFrame([
        {"model": "TF-IDF + Logistic Regression", **tfidf_metrics},
        {"model": "MiniLM + PyTorch MLP", **mlp_metrics},
    ])

    comparison.to_csv(
        PROCESSED / "ticket_model_comparison.csv",
        index=False,
    )

    report = f"""# Ticket Text Classification Report

## Dataset
- Total tickets: {len(tickets)}
- Unique ticket IDs: {tickets['ticket_id'].nunique()}
- Categories: {tickets['category'].nunique()}
- Training tickets: {len(train_df)}
- Testing tickets: {len(test_df)}
- Split: stratified 80/20, random_state={RANDOM_STATE}

## Text preprocessing
- Lowercase normalization
- URL and Markdown link removal
- Regex punctuation and number removal
- English stopword removal
- Porter stemming

## Bag of Words
- Training matrix: {bow_train.shape}
- Vocabulary size: {len(bow_vectorizer.vocabulary_)}

## TF-IDF
- Training matrix: {X_train_tfidf.shape}
- Manual TF-IDF maximum absolute difference: {max_difference:.10f}
- Manual implementation verification: PASSED

## TF-IDF + Logistic Regression
- Accuracy: {tfidf_metrics['accuracy']:.4f}
- Macro precision: {tfidf_metrics['macro_precision']:.4f}
- Macro recall: {tfidf_metrics['macro_recall']:.4f}
- Macro F1: {tfidf_metrics['macro_f1']:.4f}

## MiniLM embeddings
- Model: {MINILM_NAME}
- Embedding shape: {all_embeddings.shape}
- Embedding dimensions: {all_embeddings.shape[1]}

## MiniLM + PyTorch MLP
- Hidden layers: 128 and 64
- Epochs: {EPOCHS}
- Accuracy: {mlp_metrics['accuracy']:.4f}
- Macro precision: {mlp_metrics['macro_precision']:.4f}
- Macro recall: {mlp_metrics['macro_recall']:.4f}
- Macro F1: {mlp_metrics['macro_f1']:.4f}

## Error analysis
- TF-IDF incorrect predictions: {len(tfidf_errors)}
- MLP incorrect predictions: {len(mlp_errors)}

## Model comparison

{comparison.to_markdown(index=False)}

## Artifacts
- `ticket_bow_vectorizer.joblib`
- `ticket_tfidf_model.joblib`
- `ticket_minilm_mlp.pt`
- `ticket_label_encoder.joblib`
- `ticket_embeddings.csv`
- `ticket_model_comparison.csv`
- `ticket_prediction_errors.csv`

## Limitations
The dataset is synthetic and evenly distributed across six categories.
Results on this dataset may not represent real-world ticket performance.
The test set is held out from model training.
"""

    (DOCS / "text_report.md").write_text(report, encoding="utf-8")

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.to_string(index=False))

    print("\nGenerated files:")
    print("- data/processed/tickets_train.csv")
    print("- data/processed/tickets_test.csv")
    print("- data/processed/ticket_embeddings.csv")
    print("- data/processed/ticket_model_comparison.csv")
    print("- data/processed/ticket_prediction_errors.csv")
    print("- data/processed/ticket_tfidf_confusion_matrix.csv")
    print("- data/processed/ticket_mlp_confusion_matrix.csv")
    print("- data/processed/mlp_training_history.csv")
    print("- models/ticket_bow_vectorizer.joblib")
    print("- models/ticket_tfidf_model.joblib")
    print("- models/ticket_minilm_mlp.pt")
    print("- models/ticket_label_encoder.joblib")
    print("- docs/text_report.md")

    print(f"\nTotal runtime: {time.time() - start_time:.1f} seconds")
    print("\nPART C TRAINING COMPLETE")


if __name__ == "__main__":
    main()




def classify_ticket(text):
    """Return (predicted_category, confidence) for one ticket."""
    from src.text_inference import classify_ticket as infer_ticket
    return infer_ticket(text)
