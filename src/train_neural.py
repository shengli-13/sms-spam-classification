"""Train a neural SMS spam classifier on the prepared train/val/test splits.

The test split is used only once after early stopping on validation F1.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import env_setup  # noqa: F401  (must run before torch/numpy import)
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from config import (
    CHECKPOINT_DIR,
    ID2LABEL,
    LOGS_DIR,
    MAX_LEN,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    SEED,
    ensure_dirs,
)
from data_utils import encode_tokens, load_split, tokenize
from evaluation import bootstrap_f1_ci, compute_metrics, select_threshold
from models import build_model, count_parameters


class SMSDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, vocab: dict[str, int], max_len: int) -> None:
        self.input_ids = [
            encode_tokens(tokenize(text), vocab=vocab, max_len=max_len)
            for text in frame["text"]
        ]
        self.labels = frame["label_id"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return torch.tensor(self.input_ids[index], dtype=torch.long), torch.tensor(
            self.labels[index], dtype=torch.long
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(
    frame: pd.DataFrame,
    vocab: dict[str, int],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = SMSDataset(frame, vocab, MAX_LEN)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def predict_scores(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for input_ids, batch_labels in loader:
        input_ids = input_ids.to(device)
        batch_labels = batch_labels.to(device)
        logits = model(input_ids)
        total_loss += float(criterion(logits, batch_labels).item()) * len(batch_labels)
        probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        labels.append(batch_labels.cpu().numpy())
    return (
        np.concatenate(probabilities),
        np.concatenate(labels),
        total_loss / max(len(loader.dataset), 1),
    )


def evaluate_validation(model: nn.Module, loader: DataLoader, device: torch.device):
    """Tune the threshold on validation data only."""
    probabilities, labels, loss = predict_scores(model, loader, device)
    threshold, tuned_f1 = select_threshold(labels, probabilities, probability=True)
    return {
        "probabilities": probabilities,
        "labels": labels,
        "loss": float(loss),
        "threshold": float(threshold),
        "metrics_05": compute_metrics(labels, probabilities, 0.5),
        "metrics_tuned": compute_metrics(labels, probabilities, threshold),
        "tuned_f1": float(tuned_f1),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["textcnn", "bigru_attention", "hybrid", "hybrid_noattn"],
        default="hybrid",
    )
    parser.add_argument("--tag", default=None, help="Output name; defaults to model name")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--num-filters", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--attention-dim", type=int, default=128)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    ensure_dirs()
    tag = args.tag or args.model
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = json.loads((PROCESSED_DIR / "vocab.json").read_text(encoding="utf-8"))
    train_df = load_split("train")
    val_df = load_split("val")
    test_df = load_split("test")
    train_loader = make_loader(train_df, vocab, args.batch_size, True, args.seed)
    val_loader = make_loader(val_df, vocab, args.batch_size, False, args.seed)
    test_loader = make_loader(test_df, vocab, args.batch_size, False, args.seed)

    model_config = {
        "vocab_size": len(vocab),
        "embed_dim": args.embed_dim,
        "num_filters": args.num_filters,
        "kernel_sizes": [2, 3, 4, 5],
        "hidden_dim": args.hidden_dim,
        "attention_dim": args.attention_dim,
        "dropout": args.dropout,
        "pad_index": 0,
    }
    if args.model in {"textcnn", "bigru_attention"}:
        # Keep only arguments accepted by the selected architecture.
        if args.model == "textcnn":
            model_config.pop("hidden_dim")
            model_config.pop("attention_dim")
        elif args.model == "bigru_attention":
            model_config.pop("num_filters")
            model_config.pop("kernel_sizes")
    model = build_model(args.model, **model_config).to(device)
    num_parameters = count_parameters(model)

    counts = np.bincount(train_df["label_id"].to_numpy(), minlength=2).astype(float)
    if args.class_weight == "balanced":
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
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5
    )

    log_path = LOGS_DIR / f"{tag}_seed{args.seed}.log"
    log_lines: list[str] = []

    def log(message: str) -> None:
        print(message, flush=True)
        log_lines.append(message)

    log(f"[{datetime.now().isoformat(timespec='seconds')}] model={args.model} seed={args.seed}")
    log(f"device={device} params={num_parameters:,} class_weights={weights.tolist()}")
    log(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    best_state = None
    best_val_f1 = -1.0
    best_epoch = 0
    best_threshold = 0.5
    best_val_metrics = None
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for input_ids, labels in train_loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)
        train_loss = running_loss / max(seen, 1)

        validation = evaluate_validation(model, val_loader, device)
        scheduler.step(validation["tuned_f1"])
        current_lr = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(validation["loss"]),
                "val_f1_05": float(validation["metrics_05"]["f1"]),
                "val_f1_tuned": float(validation["tuned_f1"]),
                "val_roc_auc": float(validation["metrics_tuned"]["roc_auc"]),
                "val_pr_auc": float(validation["metrics_tuned"]["pr_auc"]),
                "threshold": float(validation["threshold"]),
                "lr": float(current_lr),
            }
        )
        log(
            "epoch={:02d} train_loss={:.4f} val_loss={:.4f} "
            "val_f1@0.5={:.4f} val_f1@tuned={:.4f} thr={:.3f} val_auc={:.4f} lr={:.2e}".format(
                epoch,
                train_loss,
                validation["loss"],
                validation["metrics_05"]["f1"],
                validation["tuned_f1"],
                validation["threshold"],
                validation["metrics_tuned"]["roc_auc"],
                current_lr,
            )
        )

        improved = validation["tuned_f1"] > best_val_f1 + 1e-6
        if improved:
            best_val_f1 = float(validation["tuned_f1"])
            best_epoch = epoch
            best_threshold = float(validation["threshold"])
            best_val_metrics = {
                "threshold": float(validation["threshold"]),
                "metrics_05": validation["metrics_05"],
                "metrics_tuned": validation["metrics_tuned"],
            }
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
            log(f"Early stopping at epoch {epoch}; best epoch {best_epoch}")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    # The test split is never used to choose a threshold.  It is evaluated
    # exactly once with the threshold selected on validation.
    val_probabilities, val_labels, val_loss = predict_scores(model, val_loader, device)
    test_probabilities, test_labels, test_loss = predict_scores(model, test_loader, device)
    validation = {
        "probabilities": val_probabilities,
        "labels": val_labels,
        "loss": float(val_loss),
        "metrics_05": compute_metrics(val_labels, val_probabilities, 0.5),
        "metrics_tuned": compute_metrics(val_labels, val_probabilities, best_threshold),
    }
    test = {
        "probabilities": test_probabilities,
        "labels": test_labels,
        "loss": float(test_loss),
        "metrics_05": compute_metrics(test_labels, test_probabilities, 0.5),
    }
    elapsed = time.perf_counter() - started

    test_pred = (test["probabilities"] >= best_threshold).astype(int)
    test_metrics_tuned = compute_metrics(test_labels, test_probabilities, best_threshold)
    bootstrap = bootstrap_f1_ci(
        test_labels, test_pred, n_boot=2000, seed=args.seed
    )

    checkpoint = {
        "state_dict": {key: value.cpu() for key, value in best_state.items()},
        "model_name": args.model,
        "model_config": model_config,
        "class_weight": args.class_weight,
        "threshold": best_threshold,
        "best_epoch": best_epoch,
        "max_len": MAX_LEN,
        "vocab_file": "data/processed/vocab.json",
        "seed": args.seed,
    }
    checkpoint_path = CHECKPOINT_DIR / f"{tag}_seed{args.seed}.pt"
    torch.save(checkpoint, checkpoint_path)

    predictions_dir = PREDICTIONS_DIR
    test_prediction_frame = test_df[
        ["message_id", "label", "label_id", "text"]
    ].copy()
    test_prediction_frame["prob_spam"] = test["probabilities"]
    test_prediction_frame["pred_spam"] = test_pred
    test_prediction_frame["threshold"] = best_threshold
    test_prediction_frame["model"] = tag
    test_prediction_frame["seed"] = args.seed
    test_prediction_frame.to_csv(
        predictions_dir / f"{tag}_seed{args.seed}_test.csv", index=False
    )
    validation_prediction_frame = val_df[
        ["message_id", "label", "label_id", "text"]
    ].copy()
    validation_prediction_frame["prob_spam"] = validation["probabilities"]
    validation_prediction_frame["pred_spam"] = (
        validation["probabilities"] >= best_threshold
    ).astype(int)
    validation_prediction_frame["threshold"] = best_threshold
    validation_prediction_frame["model"] = tag
    validation_prediction_frame["seed"] = args.seed
    validation_prediction_frame.to_csv(
        predictions_dir / f"{tag}_seed{args.seed}_val.csv", index=False
    )

    result = {
        "model": args.model,
        "tag": tag,
        "seed": args.seed,
        "device": str(device),
        "params": int(num_parameters),
        "config": {
            "epochs_max": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "embed_dim": args.embed_dim,
            "num_filters": args.num_filters,
            "hidden_dim": args.hidden_dim,
            "attention_dim": args.attention_dim,
            "patience": args.patience,
            "class_weight": args.class_weight,
            "max_len": MAX_LEN,
            "early_stop_metric": "validation F1 at tuned threshold",
        },
        "best_epoch": best_epoch,
        "num_epochs_run": len(history),
        "threshold": best_threshold,
        "selection": "best validation epoch; threshold chosen on validation only; test evaluated once with that threshold",
        "val": {
            "threshold": best_threshold,
            "metrics_05": validation["metrics_05"],
            "metrics_tuned": validation["metrics_tuned"],
        },
        "test": {
            "metrics_05": test["metrics_05"],
            "metrics_tuned": test_metrics_tuned,
            "bootstrap_ci": bootstrap,
        },
        "history": history,
        "train_seconds": round(elapsed, 2),
        "checkpoint": str(checkpoint_path.relative_to(Path(__file__).resolve().parents[1])),
    }
    metrics_path = Path(__file__).resolve().parents[1] / "artifacts" / "metrics" / (
        f"{tag}_seed{args.seed}_metrics.json"
    )
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    run_summary = {
        "model": args.model,
        "tag": tag,
        "seed": args.seed,
        "params": int(num_parameters),
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "val_f1": float(validation["metrics_tuned"]["f1"]),
        "test_f1": float(test_metrics_tuned["f1"]),
        "test_precision": float(test_metrics_tuned["precision"]),
        "test_recall": float(test_metrics_tuned["recall"]),
        "test_accuracy": float(test_metrics_tuned["accuracy"]),
        "test_roc_auc": float(test_metrics_tuned["roc_auc"]),
        "test_pr_auc": float(test_metrics_tuned["pr_auc"]),
        "train_seconds": round(elapsed, 2),
        "checkpoint": str(checkpoint_path.relative_to(Path(__file__).resolve().parents[1])),
        "metrics_file": str(metrics_path.relative_to(Path(__file__).resolve().parents[1])),
    }
    with (LOGS_DIR / "training_runs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(run_summary, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "tag": tag,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "threshold": best_threshold,
                "test_f1": test_metrics_tuned["f1"],
                "test_precision": test_metrics_tuned["precision"],
                "test_recall": test_metrics_tuned["recall"],
                "test_accuracy": test_metrics_tuned["accuracy"],
                "test_roc_auc": test_metrics_tuned["roc_auc"],
                "test_pr_auc": test_metrics_tuned["pr_auc"],
                "params": int(num_parameters),
                "seconds": round(elapsed, 2),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
