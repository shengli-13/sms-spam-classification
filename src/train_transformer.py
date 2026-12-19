"""Fine-tune DistilBERT for SMS spam classification.

The base model is loaded from a local directory produced by
``scripts/download_distilbert.py``.  Only the validation split is used for
model selection and threshold tuning; the test split is evaluated once.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import env_setup  # noqa: F401  (must run before torch/numpy import)
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    CHECKPOINT_DIR,
    LOGS_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    ROOT,
    SEED,
    ensure_dirs,
)
from data_utils import load_split
from evaluation import bootstrap_f1_ci, compute_metrics, select_threshold

# The model is loaded from disk, so do not phone home for metadata.
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def encode_split(tokenizer, frame: pd.DataFrame, max_length: int) -> tuple[torch.Tensor, ...]:
    encodings = tokenizer(
        frame["text"].tolist(),
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return (
        encodings["input_ids"],
        encodings["attention_mask"],
        torch.tensor(frame["label_id"].to_numpy(), dtype=torch.long),
    )


@torch.no_grad()
def predict(model, loader: DataLoader, device: torch.device):
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        total_loss += float(criterion(logits, labels).item()) * len(labels)
        all_probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    return (
        np.concatenate(all_probs),
        np.concatenate(all_labels),
        total_loss / max(len(loader.dataset), 1),
    )


def schedule_with_warmup(
    optimizer: torch.optim.Optimizer, num_warmup_steps: int, num_training_steps: int
):
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / max(1.0, float(num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / max(
            1.0, float(num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="artifacts/hf_models/distilbert-base-uncased")
    parser.add_argument("--tag", default="distilbert")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-epochs", type=int, default=2)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument("--save-checkpoint", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = ROOT / args.model_dir
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(
            f"Missing local model at {model_dir}. Run scripts/download_distilbert.py first."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=2,
        local_files_only=True,
        use_kernels=False,
    ).to(device)
    num_parameters = sum(p.numel() for p in model.parameters())
    train_df = load_split("train")
    val_df = load_split("val")
    test_df = load_split("test")
    train_ids, train_mask, train_labels = encode_split(tokenizer, train_df, args.max_length)
    val_ids, val_mask, val_labels = encode_split(tokenizer, val_df, args.max_length)
    test_ids, test_mask, test_labels = encode_split(tokenizer, test_df, args.max_length)

    def make_loader(ids, mask, labels, shuffle, seed):
        generator = torch.Generator()
        generator.manual_seed(seed)
        return DataLoader(
            TensorDataset(ids, mask, labels),
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=0,
            generator=generator if shuffle else None,
            pin_memory=torch.cuda.is_available(),
        )

    train_loader = make_loader(train_ids, train_mask, train_labels, True, args.seed)
    val_loader = make_loader(val_ids, val_mask, val_labels, False, args.seed)
    test_loader = make_loader(test_ids, test_mask, test_labels, False, args.seed)

    if args.class_weight == "balanced":
        counts = np.bincount(train_df["label_id"].to_numpy(), minlength=2).astype(float)
        weights = torch.tensor(
            [len(train_df) / (2.0 * counts[0]), len(train_df) / (2.0 * counts[1])],
            dtype=torch.float,
            device=device,
        )
    else:
        weights = torch.ones(2, dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = schedule_with_warmup(optimizer, warmup_steps, total_steps)

    log_path = LOGS_DIR / f"{args.tag}_seed{args.seed}.log"
    log_lines: list[str] = []

    def log(message: str) -> None:
        print(message, flush=True)
        log_lines.append(message)

    log(
        f"[{datetime.now().isoformat(timespec='seconds')}] model=distilbert "
        f"seed={args.seed} params={num_parameters:,} class_weights={weights.tolist()}"
    )
    log(f"device={device} train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    best_state = None
    best_val_f1 = -1.0
    best_epoch = 0
    best_threshold = 0.5
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)
        train_loss = running_loss / max(seen, 1)

        val_prob, val_y, val_loss = predict(model, val_loader, device)
        threshold, tuned_f1 = select_threshold(val_y, val_prob, probability=True)
        metrics_05 = compute_metrics(val_y, val_prob, 0.5)
        metrics_tuned = compute_metrics(val_y, val_prob, threshold)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_f1_05": float(metrics_05["f1"]),
                "val_f1_tuned": float(tuned_f1),
                "val_roc_auc": float(metrics_tuned["roc_auc"]),
                "val_pr_auc": float(metrics_tuned["pr_auc"]),
                "threshold": float(threshold),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        log(
            "epoch={:02d} train_loss={:.4f} val_loss={:.4f} "
            "val_f1@0.5={:.4f} val_f1@tuned={:.4f} thr={:.3f} val_auc={:.4f}".format(
                epoch,
                train_loss,
                val_loss,
                metrics_05["f1"],
                tuned_f1,
                threshold,
                metrics_tuned["roc_auc"],
            )
        )
        if tuned_f1 > best_val_f1 + 1e-6:
            best_val_f1 = float(tuned_f1)
            best_epoch = epoch
            best_threshold = float(threshold)
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
            log(f"Early stopping at epoch {epoch}; best epoch {best_epoch}")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    val_prob, val_y, val_loss = predict(model, val_loader, device)
    test_prob, test_y, test_loss = predict(model, test_loader, device)
    elapsed = time.perf_counter() - started
    val_metrics_05 = compute_metrics(val_y, val_prob, 0.5)
    val_metrics_tuned = compute_metrics(val_y, val_prob, best_threshold)
    test_metrics_05 = compute_metrics(test_y, test_prob, 0.5)
    test_metrics_tuned = compute_metrics(test_y, test_prob, best_threshold)
    test_pred = (test_prob >= best_threshold).astype(int)
    bootstrap = bootstrap_f1_ci(test_y, test_pred, n_boot=2000, seed=args.seed)

    checkpoint_path = CHECKPOINT_DIR / f"{args.tag}_seed{args.seed}.pt"
    if args.save_checkpoint:
        torch.save(
            {
                "state_dict": best_state,
                "model_name": "distilbert-base-uncased",
                "model_dir": str(model_dir.relative_to(ROOT)),
                "threshold": best_threshold,
                "best_epoch": best_epoch,
                "seed": args.seed,
                "max_length": args.max_length,
            },
            checkpoint_path,
        )

    pred_frame = test_df[["message_id", "label", "label_id", "text"]].copy()
    pred_frame["prob_spam"] = test_prob
    pred_frame["pred_spam"] = test_pred
    pred_frame["threshold"] = best_threshold
    pred_frame["model"] = args.tag
    pred_frame["seed"] = args.seed
    pred_frame.to_csv(PREDICTIONS_DIR / f"{args.tag}_seed{args.seed}_test.csv", index=False)
    val_frame = val_df[["message_id", "label", "label_id", "text"]].copy()
    val_frame["prob_spam"] = val_prob
    val_frame["pred_spam"] = (val_prob >= best_threshold).astype(int)
    val_frame["threshold"] = best_threshold
    val_frame["model"] = args.tag
    val_frame["seed"] = args.seed
    val_frame.to_csv(PREDICTIONS_DIR / f"{args.tag}_seed{args.seed}_val.csv", index=False)

    result = {
        "model": "distilbert-base-uncased",
        "tag": args.tag,
        "seed": args.seed,
        "device": str(device),
        "params": int(num_parameters),
        "config": {
            "epochs_max": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_length": args.max_length,
            "patience": args.patience,
            "class_weight": args.class_weight,
            "early_stop_metric": "validation F1 at tuned threshold",
            "schedule": "linear warmup + cosine decay",
        },
        "best_epoch": best_epoch,
        "num_epochs_run": len(history),
        "threshold": best_threshold,
        "selection": "best validation epoch; threshold chosen on validation only; test evaluated once with that threshold",
        "val": {
            "threshold": best_threshold,
            "metrics_05": val_metrics_05,
            "metrics_tuned": val_metrics_tuned,
        },
        "test": {
            "metrics_05": test_metrics_05,
            "metrics_tuned": test_metrics_tuned,
            "bootstrap_ci": bootstrap,
        },
        "history": history,
        "train_seconds": round(elapsed, 2),
        "checkpoint": (
            str(checkpoint_path.relative_to(ROOT)) if args.save_checkpoint else None
        ),
        "model_dir": str(model_dir.relative_to(ROOT)),
    }
    metrics_path = ROOT / "artifacts" / "metrics" / f"{args.tag}_seed{args.seed}_metrics.json"
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    with (LOGS_DIR / "training_runs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "model": "distilbert",
                    "tag": args.tag,
                    "seed": args.seed,
                    "params": int(num_parameters),
                    "best_epoch": best_epoch,
                    "threshold": best_threshold,
                    "val_f1": float(val_metrics_tuned["f1"]),
                    "test_f1": float(test_metrics_tuned["f1"]),
                    "test_precision": float(test_metrics_tuned["precision"]),
                    "test_recall": float(test_metrics_tuned["recall"]),
                    "test_accuracy": float(test_metrics_tuned["accuracy"]),
                    "test_roc_auc": float(test_metrics_tuned["roc_auc"]),
                    "test_pr_auc": float(test_metrics_tuned["pr_auc"]),
                    "train_seconds": round(elapsed, 2),
                    "metrics_file": str(metrics_path.relative_to(ROOT)),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    print(
        json.dumps(
            {
                "tag": args.tag,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "threshold": best_threshold,
                "val_f1": val_metrics_tuned["f1"],
                "test_f1": test_metrics_tuned["f1"],
                "test_precision": test_metrics_tuned["precision"],
                "test_recall": test_metrics_tuned["recall"],
                "test_accuracy": test_metrics_tuned["accuracy"],
                "test_roc_auc": test_metrics_tuned["roc_auc"],
                "test_pr_auc": test_metrics_tuned["pr_auc"],
                "seconds": round(elapsed, 2),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
