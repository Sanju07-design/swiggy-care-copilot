"""Reusable ticket-text cleaning, stemming and tokenization."""

import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP_WORDS = set(ENGLISH_STOP_WORDS)
STEMMER = PorterStemmer()


def clean_ticket_text(text):
    """Remove URL, email, exact order references, mentions, hashtags, punctuation and digits."""
    if not isinstance(text, str):
        raise TypeError("Ticket text must be a string.")
    value = text.lower()
    value = re.sub(r"\border\s*#?\s*ord\d+\b", " ", value)
    value = re.sub(r"\bord\d+\b", " ", value)
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"\[[^\]]+\]\([^)]+\)", " ", value)
    value = re.sub(r"\b\S+@\S+\b", " ", value)
    value = re.sub(r"(?<!\w)@[a-z0-9_]+", " ", value)
    value = re.sub(r"(?<!\w)#[a-z0-9_]+", " ", value)
    value = re.sub(r"[^a-z\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def tokenize_and_stem(text):
    """Remove English stop words and apply Porter stemming."""
    tokens = re.findall(r"\b[a-z]+\b", str(text).lower())
    return [
        STEMMER.stem(token)
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]


def clean_text(text):
    """Assignment-facing name for the light text cleaner."""
    return clean_ticket_text(text)


def preprocess(text):
    """Remove stop words and apply Porter stemming."""
    return tokenize_and_stem(clean_ticket_text(text))
