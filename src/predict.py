"""Command-line inference for the final fusion model.

Example:
    python src/predict.py --text "FREE entry! Call 09061701461 now"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

# The dataset contains non-ASCII characters such as "£" and the report UI is
# Chinese; avoid code-page encoding failures on Windows terminals.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

import env_setup  # noqa: F401
import joblib
import torch

from config import ROOT, ensure_dirs


os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402


def load_fusion():
    config_path = ROOT / "artifacts" / "metrics" / "ensemble_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    svc = joblib.load(ROOT / config["components"]["svc"]["path"])
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / config["components"]["distilbert"]["model_dir"], local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        ROOT / config["components"]["distilbert"]["model_dir"],
        num_labels=2,
        local_files_only=True,
        use_kernels=False,
    )
    checkpoint = torch.load(
        ROOT / config["components"]["distilbert"]["path"],
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return config, svc, tokenizer, model


def distilbert_probs(model, tokenizer, texts: list[str], max_length: int) -> list[float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    with torch.no_grad():
        encoding = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model(
            input_ids=encoding["input_ids"].to(device),
            attention_mask=encoding["attention_mask"].to(device),
        ).logits
        probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
    return probabilities


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        action="append",
        required=True,
        help="Message to classify; repeat for multiple messages",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON lines")
    args = parser.parse_args()
    ensure_dirs()
    config, svc, tokenizer, model = load_fusion()
    scores = svc.decision_function(args.text)
    calibration = config["components"]["svc"]
    svc_probabilities = [
        sigmoid(calibration["calibration_coef"] * float(score) + calibration["calibration_intercept"])
        for score in scores
    ]
    bert_probabilities = distilbert_probs(
        model,
        tokenizer,
        args.text,
        int(config["components"]["distilbert"]["max_length"]),
    )
    fusion = config["fusion"]
    threshold = float(fusion["threshold"])
    weight_svc = float(fusion["weight_svc"])
    for index, text in enumerate(args.text):
        probability = (
            weight_svc * svc_probabilities[index]
            + (1.0 - weight_svc) * bert_probabilities[index]
        )
        prediction = "spam" if probability >= threshold else "ham"
        row = {
            "text": text,
            "label": prediction,
            "label_zh": "垃圾短信" if prediction == "spam" else "正常短信",
            "prob_spam": round(probability, 6),
            "prob_svc": round(svc_probabilities[index], 6),
            "prob_distilbert": round(bert_probabilities[index], 6),
            "threshold": threshold,
        }
        if args.json:
            print(json.dumps(row, ensure_ascii=False))
        else:
            print(
                f"[{row['label_zh']}] p(spam)={row['prob_spam']:.4f} "
                f"(SVC={row['prob_svc']:.4f}, DistilBERT={row['prob_distilbert']:.4f})"
            )
            print(f"  {text}")


if __name__ == "__main__":
    main()
