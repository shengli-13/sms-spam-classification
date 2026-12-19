"""Text normalization, tokenization and vocabulary helpers.

The tokenizer deliberately preserves punctuation and replaces high-variance
numeric/URL/email spans with special tokens.  SMS spam is characterised by
short promotional cues such as "FREE", "WIN", "!", "£" and reply numbers, so
removing punctuation or lower-casing into a bag of words would discard useful
signals.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from config import MIN_FREQ, MAX_VOCAB, PROCESSED_DIR, SPECIAL_TOKENS

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
TOKEN_RE = re.compile(r"<url>|<email>|[a-z]+(?:'[a-z]+)?|\d+|[^\w\s]")


def canonicalize_text(text: object) -> str:
    """Unicode-normalize and collapse whitespace while keeping the message."""
    normalized = unicodedata.normalize("NFKC", str(text))
    return " ".join(normalized.split()).strip()


def tokenize(text: object) -> list[str]:
    """Lower-case, mask volatile spans and return a token list."""
    text = canonicalize_text(text).lower()
    text = URL_RE.sub(" <url> ", text)
    text = EMAIL_RE.sub(" <email> ", text)
    tokens: list[str] = []
    for token in TOKEN_RE.findall(text):
        if token in {"<url>", "<email>"}:
            tokens.append(token)
        elif token.isdigit() and len(token) >= 4:
            tokens.append("<num>")
        else:
            tokens.append(token)
    return tokens


def preprocess_for_char(text: object) -> str:
    """Normalize a message for character n-gram vectorization."""
    text = canonicalize_text(text).lower()
    text = URL_RE.sub(" <url> ", text)
    text = EMAIL_RE.sub(" <email> ", text)
    return re.sub(r"\d{4,}", " <num> ", text)


class CharTextNormalizer(BaseEstimator, TransformerMixin):
    """Apply the row-wise normalization expected by the char n-gram model."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, str):
            return preprocess_for_char(X)
        return [preprocess_for_char(text) for text in X]


def build_vocab(
    token_lists: Iterable[Iterable[str]],
    min_freq: int = MIN_FREQ,
    max_size: int = MAX_VOCAB,
) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    vocab = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
    for token, freq in counter.most_common():
        if freq < min_freq:
            break
        if token in vocab:
            continue
        vocab[token] = len(vocab)
        if len(vocab) >= max_size:
            break
    return vocab


def encode_tokens(
    tokens: Iterable[str],
    vocab: dict[str, int],
    max_len: int,
    pad_index: int = 0,
    unk_index: int = 1,
) -> list[int]:
    ids = [vocab.get(token, unk_index) for token in tokens][:max_len]
    if len(ids) < max_len:
        ids.extend([pad_index] * (max_len - len(ids)))
    return ids


def load_split(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.csv"
    return pd.read_csv(path)


def token_lengths(texts: Iterable[object]) -> pd.Series:
    return pd.Series([len(tokenize(text)) for text in texts])


def ensure_processed_dir() -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    return PROCESSED_DIR
