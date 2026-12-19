"""Train classical TF-IDF baselines with validation-only model selection.

Every candidate is fitted on the training split, scored on the validation
split, and only the best candidate of each family is finally evaluated on the
test split.  The same test messages are therefore never used to choose a
hyperparameter or a decision threshold.
"""
from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path

import env_setup  # noqa: F401  (must run before sklearn/numpy import)
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from config import (
    ARTIFACTS_DIR,
    CHECKPOINT_DIR,
    LOGS_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    SEED,
    ensure_dirs,
)
from data_utils import CharTextNormalizer, load_split, tokenize
from evaluation import bootstrap_f1_ci, compute_metrics, select_threshold

ROOT = Path(__file__).resolve().parents[1]


def make_word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=tokenize,
        preprocessor=None,
        lowercase=False,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=2,
        max_features=30000,
        sublinear_tf=True,
        dtype=np.float32,
    )


def make_char_vectorizer() -> Pipeline:
    return Pipeline(
        [
            (
                "normalize",
                CharTextNormalizer(),
            ),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=False,
                    min_df=2,
                    max_features=50000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )


def make_features(kind: str):
    if kind == "word":
        return make_word_vectorizer()
    if kind == "char":
        return make_char_vectorizer()
    if kind == "word+char":
        return FeatureUnion(
            [("word", make_word_vectorizer()), ("char", make_char_vectorizer())]
        )
    raise ValueError(f"Unknown feature kind: {kind}")


def choose_score(model, texts: pd.Series):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(texts)[:, 1], True
    if hasattr(model, "decision_function"):
        return model.decision_function(texts), False
    # DummyClassifier can expose only predict; map ham/spam to a score.
    prediction = model.predict(texts)
    return prediction.astype(float), True


def fit_and_score(
    candidate,
    train_df,
    val_df,
):
    started = time.perf_counter()
    candidate.fit(train_df["text"], train_df["label_id"])
    fit_seconds = time.perf_counter() - started
    val_scores, probability = choose_score(candidate, val_df["text"])
    y_val = val_df["label_id"].to_numpy()
    threshold, _ = select_threshold(y_val, val_scores, probability=probability)
    val_metrics = compute_metrics(y_val, val_scores, threshold)
    return {
        "val_scores": val_scores,
        "probability": probability,
        "threshold": threshold,
        "val_metrics": val_metrics,
        "fit_seconds": fit_seconds,
    }


def evaluate_test(candidate, test_df, threshold, probability):
    started = time.perf_counter()
    test_scores, score_probability = choose_score(candidate, test_df["text"])
    if score_probability != probability:
        raise RuntimeError("Score type changed between validation and test")
    test_metrics = compute_metrics(test_df["label_id"].to_numpy(), test_scores, threshold)
    test_pred = (test_scores >= threshold).astype(int)
    bootstrap = bootstrap_f1_ci(
        test_df["label_id"].to_numpy(), test_pred, n_boot=2000, seed=SEED
    )
    return {
        "test_scores": test_scores,
        "test_metrics": test_metrics,
        "bootstrap_ci": bootstrap,
        "inference_seconds": time.perf_counter() - started,
    }


def make_candidates():
    candidates = []
    candidates.append(
        {
            "family": "dummy",
            "name": "Majority class (ham)",
            "feature_kind": "none",
            "params": {"strategy": "most_frequent"},
            "factory": lambda: DummyClassifier(strategy="most_frequent"),
        }
    )
    for alpha in [0.05, 0.1, 0.3, 1.0]:
        for fit_prior in [True, False]:
            candidates.append(
                {
                    "family": "naive_bayes",
                    "name": "MultinomialNB",
                    "feature_kind": "word+char",
                    "params": {"alpha": alpha, "fit_prior": fit_prior},
                    "factory": partial(
                        Pipeline,
                        [
                            ("features", make_features("word+char")),
                            (
                                "classifier",
                                MultinomialNB(alpha=alpha, fit_prior=fit_prior),
                            ),
                        ],
                    ),
                }
            )
    for feature_kind in ["word", "char", "word+char"]:
        for C in [1.0, 2.0, 4.0, 8.0, 16.0]:
            for class_weight in [None, "balanced"]:
                candidates.append(
                    {
                        "family": "logistic_regression",
                        "name": "LogisticRegression",
                        "feature_kind": feature_kind,
                        "params": {"C": C, "class_weight": class_weight},
                        "factory": partial(
                            Pipeline,
                            [
                                ("features", make_features(feature_kind)),
                                (
                                    "classifier",
                                    LogisticRegression(
                                        C=C,
                                        class_weight=class_weight,
                                        max_iter=5000,
                                        solver="liblinear",
                                        random_state=SEED,
                                    ),
                                ),
                            ],
                        ),
                    }
                )
    for feature_kind in ["word", "char", "word+char"]:
        for C in [0.25, 0.5, 1.0, 2.0, 4.0]:
            for class_weight in [None, "balanced"]:
                candidates.append(
                    {
                        "family": "linear_svm",
                        "name": "LinearSVC",
                        "feature_kind": feature_kind,
                        "params": {"C": C, "class_weight": class_weight},
                        "factory": partial(
                            Pipeline,
                            [
                                ("features", make_features(feature_kind)),
                                (
                                    "classifier",
                                    LinearSVC(
                                        C=C,
                                        class_weight=class_weight,
                                        max_iter=10000,
                                        random_state=SEED,
                                    ),
                                ),
                            ],
                        ),
                    }
                )
    return candidates


def main() -> None:
    ensure_dirs()
    train_df = load_split("train")
    val_df = load_split("val")
    test_df = load_split("test")
    candidates = make_candidates()
    results = []
    best_by_family = {}
    best_model_by_family = {}
    print(f"Evaluating {len(candidates)} baseline candidates on validation data...")

    for index, spec in enumerate(candidates, start=1):
        candidate = spec["factory"]()
        scored = fit_and_score(candidate, train_df, val_df)
        record = {
            "family": spec["family"],
            "name": spec["name"],
            "feature_kind": spec["feature_kind"],
            "params": spec["params"],
            "score_type": "probability" if scored["probability"] else "decision_function",
            "val_metrics": scored["val_metrics"],
            "fit_seconds": round(scored["fit_seconds"], 3),
        }
        results.append(record)
        family = spec["family"]
        current_best = best_by_family.get(family)
        if current_best is None or record["val_metrics"]["f1"] > current_best["val_metrics"]["f1"]:
            best_by_family[family] = record
            best_model_by_family[family] = candidate
        if index % 10 == 0 or index == len(candidates):
            print(f"  {index}/{len(candidates)} fitted")

    # Evaluate the best candidate of every family on test, and save a few curves.
    family_outputs = {}
    for family, record in best_by_family.items():
        candidate = best_model_by_family[family]
        test = evaluate_test(
            candidate,
            test_df,
            threshold=record["val_metrics"]["threshold"],
            probability=record["score_type"] == "probability",
        )
        metrics = {
            **record,
            "threshold": record["val_metrics"]["threshold"],
            "test_metrics": test["test_metrics"],
            "bootstrap_ci": test["bootstrap_ci"],
            "inference_seconds": round(test["inference_seconds"], 4),
        }
        family_outputs[family] = metrics
        prediction_frame = test_df[["message_id", "label", "label_id", "text"]].copy()
        prediction_frame["score"] = test["test_scores"]
        prediction_frame["threshold"] = record["val_metrics"]["threshold"]
        prediction_frame["pred_spam"] = (
            test["test_scores"] >= record["val_metrics"]["threshold"]
        ).astype(int)
        prediction_frame["model"] = family
        prediction_frame.to_csv(PREDICTIONS_DIR / f"baseline_{family}_test.csv", index=False)

    global_family = max(
        family_outputs, key=lambda family: family_outputs[family]["val_metrics"]["f1"]
    )
    global_model = best_model_by_family[global_family]
    global_output = family_outputs[global_family]
    joblib.dump(global_model, CHECKPOINT_DIR / "best_baseline.joblib")

    # Best test result per feature representation, conditional on family.  This
    # table is the basis for the feature-ablation discussion.
    feature_summary = {}
    for feature_kind in ["word", "char", "word+char"]:
        rows = [row for row in results if row["feature_kind"] == feature_kind]
        if rows:
            best = max(rows, key=lambda row: row["val_metrics"]["f1"])
            feature_summary[feature_kind] = best

    output = {
        "protocol": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "selection_metric": "validation F1 with threshold tuned on validation",
            "seed": SEED,
            "features": "TF-IDF word (1,2)-grams or char_wb (3,5)-grams; min_df=2; sublinear_tf=True",
        },
        "global_best_family": global_family,
        "global_best": global_output,
        "best_by_family": family_outputs,
        "best_by_feature_kind": feature_summary,
        "all_candidates": results,
        "test_predictions": str(
            (PREDICTIONS_DIR / f"baseline_{global_family}_test.csv").relative_to(ROOT)
        ),
    }
    (METRICS_DIR / "baselines_results.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        family: {
            "val_f1": round(item["val_metrics"]["f1"], 4),
            "test_f1": round(item["test_metrics"]["f1"], 4),
            "test_accuracy": round(item["test_metrics"]["accuracy"], 4),
            "test_precision": round(item["test_metrics"]["precision"], 4),
            "test_recall": round(item["test_metrics"]["recall"], 4),
            "threshold": round(item["threshold"], 4),
            "params": item["params"],
            "feature_kind": item["feature_kind"],
        }
        for family, item in family_outputs.items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Global best baseline: {global_family}")
    with (LOGS_DIR / "training_runs.jsonl").open("a", encoding="utf-8") as handle:
        for family, item in family_outputs.items():
            handle.write(
                json.dumps(
                    {
                        "model": family,
                        "tag": f"baseline_{family}",
                        "seed": SEED,
                        "test_f1": item["test_metrics"]["f1"],
                        "test_accuracy": item["test_metrics"]["accuracy"],
                        "test_precision": item["test_metrics"]["precision"],
                        "test_recall": item["test_metrics"]["recall"],
                        "test_roc_auc": item["test_metrics"]["roc_auc"],
                        "test_pr_auc": item["test_metrics"]["pr_auc"],
                        "threshold": item["threshold"],
                        "params": item["params"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
