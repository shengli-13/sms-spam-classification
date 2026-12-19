"""Compile all real experiment outputs into one results.json and a CSV table."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Iterable

from config import ARTIFACTS_DIR, METRICS_DIR, ROOT, SEED

METRIC_KEYS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "roc_auc",
    "pr_auc",
]
CONFUSION_KEYS = ["tn", "fp", "fn", "tp", "n", "n_positive"]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_values(values: Iterable[float]) -> dict[str, object]:
    values = [float(value) for value in values]
    return {
        "mean": mean(values),
        "std": pstdev(values) if len(values) > 1 else 0.0,
        "values": values,
        "n": len(values),
    }


def pack_metrics(rows: list[dict], source: str) -> dict[str, object]:
    packed = {}
    for key in METRIC_KEYS + CONFUSION_KEYS:
        packed[key] = summarize_values(row[key] for row in rows)
    return {"source": source, "n_runs": len(rows), **packed}


def neural_runs(tag: str) -> list[dict]:
    rows = []
    for path in sorted(METRICS_DIR.glob(f"{tag}_seed*_metrics.json")):
        data = load_json(path)
        rows.append(
            {
                "seed": data["seed"],
                "threshold": data["threshold"],
                "params": data["params"],
                "val_f1": data["val"]["metrics_tuned"]["f1"],
                "test": data["test"]["metrics_tuned"],
                "metrics_file": str(path.relative_to(ROOT)),
            }
        )
    return rows


def distilbert_runs(tag: str = "distilbert") -> list[dict]:
    rows = []
    for path in sorted(METRICS_DIR.glob(f"{tag}_seed*_metrics.json")):
        data = load_json(path)
        rows.append(
            {
                "seed": data["seed"],
                "threshold": data["threshold"],
                "params": data["params"],
                "val_f1": data["val"]["metrics_tuned"]["f1"],
                "test": data["test"]["metrics_tuned"],
                "metrics_file": str(path.relative_to(ROOT)),
            }
        )
    return rows


def main() -> None:
    dataset_stats = load_json(ROOT / "data" / "processed" / "dataset_stats.json")
    baselines = load_json(METRICS_DIR / "baselines_results.json")
    models = []

    baseline_names = {
        "dummy": "Majority class (ham)",
        "naive_bayes": "MultinomialNB",
        "logistic_regression": "LogisticRegression (char)",
        "linear_svm": "LinearSVC (char)",
    }
    for family, display in baseline_names.items():
        item = baselines["best_by_family"][family]
        models.append(
            {
                "name": display,
                "short_name": display,
                "family": "classical",
                "seeds": [SEED],
                "params": None,
                "feature_kind": item["feature_kind"],
                "hyperparameters": item["params"],
                "threshold": item["threshold"],
                "val_f1": summarize_values([item["val_metrics"]["f1"]]),
                "test": pack_metrics([item["test_metrics"]], "real test run"),
                "details": item,
            }
        )

    for key, display, family in [
        ("textcnn", "TextCNN", "self_built_neural"),
        ("bigru_attention", "BiGRU-Attention", "self_built_neural"),
        ("hybrid_nw", "HybridSpamNet", "self_built_neural"),
        ("hybrid_cw", "HybridSpamNet + class weights", "self_built_neural"),
        ("hybrid_noattn", "HybridSpamNet without attention", "self_built_neural"),
        ("distilbert", "DistilBERT", "pretrained_transformer"),
    ]:
        runs = neural_runs(key)
        if not runs:
            continue
        models.append(
            {
                "name": display,
                "short_name": display,
                "family": family,
                "seeds": [run["seed"] for run in runs],
                "params": runs[0]["params"],
                "threshold": [run["threshold"] for run in runs],
                "val_f1": summarize_values(run["val_f1"] for run in runs),
                "test": pack_metrics([run["test"] for run in runs], "real test runs"),
                "details": runs,
            }
        )

    ensemble_path = METRICS_DIR / "ensemble_results.json"
    ensemble = load_json(ensemble_path) if ensemble_path.exists() else None
    if ensemble:
        models.append(
            {
                "name": "Ensemble (LinearSVC + DistilBERT)",
                "short_name": "Ensemble",
                "family": "fusion",
                "seeds": [ensemble["seed"]],
                "params": "LinearSVC + 66.96M DistilBERT",
                "threshold": ensemble["config"]["fusion"]["threshold"],
                "fusion_weight_svc": ensemble["config"]["fusion"]["weight_svc"],
                "val_f1": summarize_values([ensemble["val"]["f1"]]),
                "test": pack_metrics([ensemble["test"]["metrics"]], "real test run"),
                "bootstrap_ci": ensemble["test"]["bootstrap_ci"],
                "details": ensemble,
            }
        )

    # Feature-representation ablation inside LinearSVC, using validation F1 only.
    feature_ablation = {}
    for feature_kind in ["word", "char", "word+char"]:
        candidates = [
            row
            for row in baselines["all_candidates"]
            if row["family"] == "linear_svm" and row["feature_kind"] == feature_kind
        ]
        if candidates:
            best = max(candidates, key=lambda row: row["val_metrics"]["f1"])
            feature_ablation[feature_kind] = {
                "val_f1": best["val_metrics"]["f1"],
                "precision": best["val_metrics"]["precision"],
                "recall": best["val_metrics"]["recall"],
                "hyperparameters": best["params"],
            }

    ablations = {
        "feature_representation_linear_svm_val": feature_ablation,
        "attention_ablation": {},
        "class_weight_ablation": {},
    }
    hybrid = next((m for m in models if m["name"] == "HybridSpamNet"), None)
    no_attn = next(
        (m for m in models if m["name"] == "HybridSpamNet without attention"), None
    )
    if hybrid and no_attn:
        ablations["attention_ablation"] = {
            "with_attention": {
                "test_f1_mean": hybrid["test"]["f1"]["mean"],
                "test_f1_std": hybrid["test"]["f1"]["std"],
                "seeds": hybrid["seeds"],
            },
            "without_attention": {
                "test_f1_mean": no_attn["test"]["f1"]["mean"],
                "test_f1_std": no_attn["test"]["f1"]["std"],
                "seeds": no_attn["seeds"],
            },
        }
    weighted = next(
        (m for m in models if m["name"] == "HybridSpamNet + class weights"), None
    )
    unweighted_seed42 = None
    if hybrid:
        unweighted_seed42 = next(
            (run for run in hybrid["details"] if run["seed"] == 42), None
        )
    if weighted and unweighted_seed42:
        ablations["class_weight_ablation"] = {
            "note": "same architecture and seed=42; only loss weighting differs",
            "unweighted_test_f1": unweighted_seed42["test"]["f1"],
            "weighted_test_f1": weighted["test"]["f1"]["mean"],
            "unweighted_val_f1": unweighted_seed42["val_f1"],
            "weighted_val_f1": weighted["val_f1"]["mean"],
        }

    best_model = None
    if ensemble:
        best_model = "Ensemble (LinearSVC + DistilBERT)"
    best_single = max(
        (model for model in models if model["short_name"] != "Ensemble"),
        key=lambda model: (model["test"]["f1"]["mean"], model["val_f1"]["mean"]),
    )
    best_deep = max(
        (model for model in models if model["family"] in {"self_built_neural", "pretrained_transformer"}),
        key=lambda model: model["test"]["f1"]["mean"],
    )

    output = {
        "project": "SMS Spam Classification - Deep Learning Practice",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset_stats,
        "protocol": {
            "split": "stratified 70/15/15 after exact-duplicate removal",
            "test_usage": (
                "hyperparameters and thresholds selected on validation; test used for final evaluation"
            ),
            "metrics": METRIC_KEYS,
            "bootstrap": "2000 percentile bootstrap resamples, seed=seed of run",
        },
        "models": models,
        "best_model": best_model,
        "best_single_model": best_single["name"],
        "best_deep_model": best_deep["name"],
        "ablations": ablations,
        "ensemble_config": ensemble["config"] if ensemble else None,
        "feature_ablation_note": (
            "The feature ablation reports validation F1 for LinearSVC candidates; it was not "
            "used to retune the final model on test."
        ),
        "source_files": {
            "dataset_stats": "data/processed/dataset_stats.json",
            "baselines": "artifacts/metrics/baselines_results.json",
            "ensemble": "artifacts/metrics/ensemble_results.json" if ensemble else None,
            "checkpoints": "artifacts/checkpoints/",
            "figures": "artifacts/figures/",
        },
    }
    for path in [ROOT / "results.json", ARTIFACTS_DIR / "results.json"]:
        path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = METRICS_DIR / "model_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "family",
                "seeds",
                "val_f1_mean",
                "test_accuracy_mean",
                "test_precision_mean",
                "test_recall_mean",
                "test_f1_mean",
                "test_f1_std",
                "test_roc_auc_mean",
                "test_pr_auc_mean",
                "params",
            ]
        )
        for model in models:
            writer.writerow(
                [
                    model["name"],
                    model["family"],
                    "|".join(str(seed) for seed in model["seeds"]),
                    f"{model['val_f1']['mean']:.4f}",
                    f"{model['test']['accuracy']['mean']:.4f}",
                    f"{model['test']['precision']['mean']:.4f}",
                    f"{model['test']['recall']['mean']:.4f}",
                    f"{model['test']['f1']['mean']:.4f}",
                    f"{model['test']['f1']['std']:.4f}",
                    f"{model['test']['roc_auc']['mean']:.4f}",
                    f"{model['test']['pr_auc']['mean']:.4f}",
                    model["params"],
                ]
            )
    print(f"wrote {ROOT / 'results.json'}")
    print(f"wrote {csv_path}")
    for model in models:
        print(
            f"{model['short_name']:<34} F1={model['test']['f1']['mean']:.4f} "
            f"±{model['test']['f1']['std']:.4f} "
            f"P={model['test']['precision']['mean']:.4f} "
            f"R={model['test']['recall']['mean']:.4f} "
            f"AUC={model['test']['roc_auc']['mean']:.4f}"
        )


if __name__ == "__main__":
    main()
