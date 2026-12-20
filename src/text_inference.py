"""Load the trained ticket classifier and predict ticket categories."""

from functools import lru_cache
from pathlib import Path

import joblib

from src.text_preprocessing import clean_ticket_text


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ticket_tfidf_v1.pkl"
FALLBACK_MODEL_PATH = ROOT / "models" / "ticket_tfidf_model.joblib"


@lru_cache(maxsize=1)
def load_ticket_classifier():
    """Load the saved TF-IDF vectorizer and classification model once."""
    model_path = MODEL_PATH if MODEL_PATH.exists() else FALLBACK_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(
            f"Ticket model not found: {MODEL_PATH} or {FALLBACK_MODEL_PATH}. Run python -m src.text first."
        )

    artifact = joblib.load(model_path)

    if not isinstance(artifact, dict):
        raise ValueError("Unexpected ticket model artifact format.")

    if "vectorizer" not in artifact or "model" not in artifact:
        raise ValueError("Ticket model artifact is missing required components.")

    return artifact


def classify_ticket_details(ticket_text):
    """
    Predict a ticket category.

    Returns the predicted category, confidence and probabilities
    for every category.
    """
    if not isinstance(ticket_text, str):
        raise TypeError("ticket_text must be a string.")

    if not ticket_text.strip():
        raise ValueError("ticket_text cannot be empty.")

    artifact = load_ticket_classifier()

    cleaned_text = clean_ticket_text(ticket_text)

    vectorizer = artifact["vectorizer"]
    model = artifact["model"]

    features = vectorizer.transform([cleaned_text])
    predicted_category = str(model.predict(features)[0])

    if not hasattr(model, "predict_proba"):
        raise TypeError("The saved classifier does not support predict_proba.")

    probabilities_array = model.predict_proba(features)[0]
    categories = model.classes_

    probabilities = {
        str(category): float(probability)
        for category, probability in zip(categories, probabilities_array)
    }

    confidence = probabilities[predicted_category]

    return {
        "category": predicted_category,
        "confidence": round(confidence, 4),
        "probabilities": {
            category: round(probability, 4)
            for category, probability in probabilities.items()
        },
    }



def classify_ticket(ticket_text):
    """Return the predicted ticket category and confidence as a tuple."""
    result = classify_ticket_details(ticket_text)
    return result["category"], result["confidence"]
