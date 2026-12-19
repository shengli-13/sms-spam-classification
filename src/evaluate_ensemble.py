"""Late-fusion of the char TF-IDF LinearSVC and fine-tuned DistilBERT.

Protocol
--------
1. Both component models are already trained on the training split.
2. The SVC decision scores are mapped to probabilities with a one-dimensional
   logistic calibration fitted on the validation split.
3. The fusion weight and the decision threshold are selected on validation.
4. The test split is evaluated once with the selected fusion.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import env_setup  # noqa: F401
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from config import (
    CHECKPOINT_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    ROOT,
    SEED,
    ensure_dirs,
)
from data_utils import load_split
from evaluation import bootstrap_f1_ci, compute_metrics, select_threshold

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402


@torch.no_grad()
def distilbert_probabilities(model, tokenizer, texts: list[str], max_length: int, device):
    encoding = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    dataset = TensorDataset(encoding["input_ids"], encoding["attention_mask"])
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    probabilities = []
    model.eval()
    for input_ids, attention_mask in loader:
        logits = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
        ).logits
        probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probabilities)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svc-model", default="artifacts/checkpoints/best_baseline.joblib")
    parser.add_argument(
        "--distilbert-checkpoint", default="artifacts/checkpoints/distilbert_seed42.pt"
    )
    parser.add_argument(
        "--distilbert-dir", default="artifacts/hf_models/distilbert-base-uncased"
    )
    parser.add_argument("--tag", default="ensemble")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    ensure_dirs()
    val_df = load_split("val")
    test_df = load_split("test")

    # --- char TF-IDF LinearSVC branch -------------------------------------
    svc = joblib.load(ROOT / args.svc_model)
    val_svc_scores = svc.decision_function(val_df["text"])
    test_svc_scores = svc.decision_function(test_df["text"])
    calibration = LogisticRegression().fit(
        val_svc_scores.reshape(-1, 1), val_df["label_id"].to_numpy()
    )
    val_svc_prob = calibration.predict_proba(val_svc_scores.reshape(-1, 1))[:, 1]
    test_svc_prob = calibration.predict_proba(test_svc_scores.reshape(-1, 1))[:, 1]

    # --- DistilBERT branch ------------------------------------------------
    checkpoint = torch.load(
        ROOT / args.distilbert_checkpoint, map_location="cpu", weights_only=False
    )
    model_dir = ROOT / args.distilbert_dir
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=2,
        local_files_only=True,
        use_kernels=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    max_length = int(checkpoint.get("max_length", 160))
    val_distil_prob = distilbert_probabilities(
        model, tokenizer, val_df["text"].tolist(), max_length, device
    )
    test_distil_prob = distilbert_probabilities(
        model, tokenizer, test_df["text"].tolist(), max_length, device
    )

    y_val = val_df["label_id"].to_numpy()
    # --- Validation-only fusion selection ---------------------------------
    best = None
    for weight_svc in np.round(np.linspace(0.0, 1.0, 21), 2):
        blended = weight_svc * val_svc_prob + (1.0 - weight_svc) * val_distil_prob
        threshold, f1 = select_threshold(y_val, blended, probability=True)
        pr_auc = float(average_precision_score(y_val, blended))
        candidate = (f1, pr_auc, -abs(float(threshold) - 0.5), weight_svc, threshold)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    _, _, _, best_weight_svc, best_threshold = best
    val_blended = best_weight_svc * val_svc_prob + (1.0 - best_weight_svc) * val_distil_prob
    test_blended = best_weight_svc * test_svc_prob + (1.0 - best_weight_svc) * test_distil_prob

    val_metrics = compute_metrics(y_val, val_blended, best_threshold)
    test_metrics = compute_metrics(
        test_df["label_id"].to_numpy(), test_blended, best_threshold
    )
    test_pred = (test_blended >= best_threshold).astype(int)
    bootstrap = bootstrap_f1_ci(
        test_df["label_id"].to_numpy(), test_pred, n_boot=2000, seed=args.seed
    )

    config = {
        "components": {
            "svc": {
                "path": args.svc_model,
                "calibration_coef": float(calibration.coef_[0, 0]),
                "calibration_intercept": float(calibration.intercept_[0]),
            },
            "distilbert": {
                "path": args.distilbert_checkpoint,
                "model_dir": args.distilbert_dir,
                "max_length": max_length,
            },
        },
        "fusion": {
            "weight_svc": float(best_weight_svc),
            "weight_distilbert": float(1.0 - best_weight_svc),
            "threshold": float(best_threshold),
            "selection": "validation F1, then PR-AUC, then threshold closest to 0.5",
        },
        "tag": args.tag,
    }
    (METRICS_DIR / "ensemble_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    result = {
        "tag": args.tag,
        "seed": args.seed,
        "protocol": (
            "SVC scores calibrated on validation; fusion weight and threshold selected on validation; "
            "test evaluated once"
        ),
        "config": config,
        "components": {
            "svc": {
                "val": compute_metrics(y_val, val_svc_prob, 0.5),
                "test": compute_metrics(
                    test_df["label_id"].to_numpy(), test_svc_prob, 0.5
                ),
            },
            "distilbert": {
                "val": compute_metrics(y_val, val_distil_prob, 0.5),
                "test": compute_metrics(
                    test_df["label_id"].to_numpy(), test_distil_prob, 0.5
                ),
            },
        },
        "val": val_metrics,
        "test": {"metrics": test_metrics, "bootstrap_ci": bootstrap},
    }
    (METRICS_DIR / "ensemble_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def save_predictions(frame, svc_p, distil_p, blended, path):
        out = frame[["message_id", "label", "label_id", "text"]].copy()
        out["prob_svc_calibrated"] = svc_p
        out["prob_distilbert"] = distil_p
        out["prob_ensemble"] = blended
        out["threshold"] = best_threshold
        out["pred_spam"] = (blended >= best_threshold).astype(int)
        out["model"] = args.tag
        out.to_csv(path, index=False)

    save_predictions(
        val_df,
        val_svc_prob,
        val_distil_prob,
        val_blended,
        PREDICTIONS_DIR / f"{args.tag}_val.csv",
    )
    save_predictions(
        test_df,
        test_svc_prob,
        test_distil_prob,
        test_blended,
        PREDICTIONS_DIR / f"{args.tag}_test.csv",
    )
    print(
        json.dumps(
            {
                "weight_svc": best_weight_svc,
                "threshold": best_threshold,
                "val_f1": val_metrics["f1"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_pr_auc": test_metrics["pr_auc"],
                "bootstrap_ci": bootstrap,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
