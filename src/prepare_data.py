"""Prepare the UCI SMS Spam Collection for modelling.

Outputs
-------
data/processed/{train,val,test}.csv
data/processed/vocab.json
data/processed/dataset_stats.json

The raw corpus is read-only.  Exact duplicate messages (after Unicode and
whitespace normalization and lower-casing) are removed before splitting so the
same message cannot appear in both training and test data.  The final split is
stratified 70/15/15 and uses a fixed seed.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

import env_setup  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    DATASET_URL,
    ID2LABEL,
    LABEL2ID,
    MAX_LEN,
    MAX_VOCAB,
    MIN_FREQ,
    PROCESSED_DIR,
    RAW_TSV,
    RAW_ZIP,
    RAW_ZIP_SHA256,
    SEED,
    ensure_dirs,
)
from data_utils import build_vocab, canonicalize_text, tokenize


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_token_lengths(token_lists: list[list[str]]) -> dict[str, float]:
    lengths = np.array([len(tokens) for tokens in token_lists], dtype=float)
    return {
        "count": int(lengths.size),
        "mean": round(float(lengths.mean()), 3),
        "std": round(float(lengths.std()), 3),
        "min": int(lengths.min()),
        "p50": float(np.percentile(lengths, 50)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
        "coverage_at_max_len": round(float((lengths <= MAX_LEN).mean()), 4),
        "truncated_count": int((lengths > MAX_LEN).sum()),
    }


def main() -> None:
    ensure_dirs()
    if not RAW_TSV.exists():
        raise FileNotFoundError(
            f"Missing raw corpus {RAW_TSV}. Run `python scripts/download_data.py` first."
        )

    raw = pd.read_csv(
        RAW_TSV,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
    )
    raw["label"] = raw["label"].str.strip().str.lower()
    raw["message_id"] = np.arange(len(raw))
    raw["text"] = raw["text"].map(canonicalize_text)
    raw["dedup_key"] = raw["text"].str.lower()

    # Exact duplicates have no label conflicts in this corpus.  Assert that
    # rather than silently discarding a contradictory record.
    conflicts = int(raw.groupby("dedup_key")["label"].nunique().gt(1).sum())
    if conflicts:
        raise ValueError(f"Found {conflicts} duplicate texts with conflicting labels")

    dedup = raw.drop_duplicates(subset="dedup_key", keep="first").copy()
    dedup["label_id"] = dedup["label"].map(LABEL2ID)

    train_df, temp_df = train_test_split(
        dedup,
        test_size=0.30,
        random_state=SEED,
        stratify=dedup["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_df["label"],
    )

    for name, frame in [("train", train_df), ("val", val_df), ("test", test_df)]:
        frame["split"] = name
        frame = frame.sort_index()
        frame.to_csv(
            PROCESSED_DIR / f"{name}.csv",
            index=False,
            columns=[
                "message_id",
                "label",
                "label_id",
                "text",
                "split",
            ],
        )

    train_tokens = [tokenize(text) for text in train_df["text"]]
    vocab = build_vocab(train_tokens, min_freq=MIN_FREQ, max_size=MAX_VOCAB)
    (PROCESSED_DIR / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    all_tokens = [tokenize(text) for text in dedup["text"]]
    spam_tokens = Counter(
        token
        for tokens, label in zip(all_tokens, dedup["label"])
        if label == "spam"
        for token in tokens
    )
    ham_tokens = Counter(
        token
        for tokens, label in zip(all_tokens, dedup["label"])
        if label == "ham"
        for token in tokens
    )

    def top_terms(counter: Counter[str], n: int = 20) -> list[dict[str, object]]:
        return [{"token": token, "count": int(count)} for token, count in counter.most_common(n)]

    stats = {
        "source": {
            "name": "SMS Spam Collection v.1",
            "url": DATASET_URL,
            "raw_file": "data/raw/SMSSpamCollection",
            "raw_rows": int(len(raw)),
            "readme_claimed_rows": 5574,
            "note": "The UCI README states 5,574 messages; the downloaded corpus has 5,572 labelled rows. Reports use the actual row count from the local file.",
            "downloaded": date.today().isoformat(),
            "raw_sha256": sha256(RAW_TSV),
            "zip_sha256": sha256(RAW_ZIP) if RAW_ZIP.exists() else None,
            "zip_sha256_expected": RAW_ZIP_SHA256,
        },
        "raw_label_counts": {k: int(v) for k, v in raw["label"].value_counts().items()},
        "duplicates": {
            "raw_unique_dedup_keys": int(raw["dedup_key"].nunique()),
            "removed": int(len(raw) - len(dedup)),
            "conflicting_label_groups": conflicts,
            "rule": "case-insensitive exact match after NFKC + whitespace collapse",
        },
        "deduplicated_rows": int(len(dedup)),
        "deduplicated_label_counts": {
            k: int(v) for k, v in dedup["label"].value_counts().items()
        },
        "split": {
            "strategy": "stratified 70/15/15, random_state=42, no exact duplicates across splits",
            "counts": {
                name: {
                    "rows": int(len(frame)),
                    "ham": int((frame["label"] == "ham").sum()),
                    "spam": int((frame["label"] == "spam").sum()),
                    "spam_ratio": round(float((frame["label"] == "spam").mean()), 4),
                }
                for name, frame in [("train", train_df), ("val", val_df), ("test", test_df)]
            },
        },
        "tokenization": {
            "rules": "NFKC -> lower -> URL/email placeholders -> word/punctuation tokens -> long digit runs to <num>; max_len=80",
            "max_len": MAX_LEN,
            "min_freq": MIN_FREQ,
            "vocab_size": len(vocab),
            "all": summarize_token_lengths(all_tokens),
            "spam": summarize_token_lengths(
                [tokens for tokens, label in zip(all_tokens, dedup["label"]) if label == "spam"]
            ),
            "ham": summarize_token_lengths(
                [tokens for tokens, label in zip(all_tokens, dedup["label"]) if label == "ham"]
            ),
        },
        "top_tokens": {
            "spam": top_terms(spam_tokens),
            "ham": top_terms(ham_tokens),
        },
        "labels": {str(k): v for k, v in ID2LABEL.items()},
    }
    (PROCESSED_DIR / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats["split"], ensure_ascii=False, indent=2))
    print(f"deduplicated={len(dedup)} vocab={len(vocab)}")


if __name__ == "__main__":
    main()
