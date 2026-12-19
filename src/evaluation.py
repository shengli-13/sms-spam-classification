"""Metric utilities shared by baselines and neural models."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, object]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    probability: bool = True,
    n_grid: int = 401,
) -> tuple[float, float]:
    """Select a threshold on validation data by maximising F1.

    Ties are broken by closeness to the conventional threshold (0.5 for
    probabilities, 0.0 for decision-function scores).
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if probability:
        grid = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), [0.5]]))
        default = 0.5
    else:
        low, high = float(scores.min()), float(scores.max())
        grid = np.unique(np.concatenate([np.linspace(low, high, n_grid), [0.0]]))
        default = 0.0
    best_f1 = -1.0
    best_threshold = default
    best_distance = float("inf")
    for threshold in grid:
        prediction = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, prediction, zero_division=0)
        distance = abs(float(threshold) - default)
        if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and distance < best_distance):
            best_f1 = float(f1)
            best_threshold = float(threshold)
            best_distance = distance
    return best_threshold, best_f1


def bootstrap_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap interval for F1."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        values.append(f1_score(y_true[indices], y_pred[indices], zero_division=0))
    values = np.asarray(values)
    return {
        "f1_bootstrap_mean": float(values.mean()),
        "f1_ci_low": float(np.quantile(values, alpha / 2)),
        "f1_ci_high": float(np.quantile(values, 1 - alpha / 2)),
        "n_boot": int(n_boot),
    }


def mcnemar_test(
    y_true: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
) -> dict[str, float]:
    """Exact McNemar test between two classifiers' paired predictions."""
    y_true = np.asarray(y_true).astype(int)
    correct_a = np.asarray(prediction_a).astype(int) == y_true
    correct_b = np.asarray(prediction_b).astype(int) == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(b, b + c, p=0.5).pvalue)
    return {"a_right_b_wrong": b, "b_right_a_wrong": c, "p_value": p_value}
