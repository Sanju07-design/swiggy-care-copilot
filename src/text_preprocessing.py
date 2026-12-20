"""Reusable text preprocessing functions for ticket classification."""

import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP_WORDS = set(ENGLISH_STOP_WORDS)
STEMMER = PorterStemmer()


def clean_ticket_text(text):
    """Normalize ticket text and remove URLs, emails and punctuation."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\b\S+@\S+\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_stem(text):
    """Remove stopwords and apply Porter stemming."""
    tokens = re.findall(r"\b[a-z]+\b", str(text).lower())

    return [
        STEMMER.stem(token)
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]
