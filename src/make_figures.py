"""Generate all figures used in the report from real artifacts."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import env_setup  # noqa: F401
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score

from config import FIGURES_DIR, ROOT
from data_utils import load_split, tokenize

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["font.size"] = 10

COLORS = {
    "ham": "#4C78A8",
    "spam": "#E45756",
    "classical": "#8C8C8C",
    "self_built_neural": "#54A24B",
    "pretrained_transformer": "#F58518",
    "fusion": "#B279A2",
    "ink": "#222222",
    "light": "#F4F4F4",
}

STOPWORDS = set(
    """a an the and or but if then to of in on at by for with from is are was were be been being am
    i you your my me we our he she it they them their this that these those as so not no do does did
    have has had will would can could should just very too also there here when where why how all any
    some such than about into over under again more most other own same only up down out off s t
    gt lt amp""".split()
)


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def make_dataset_overview() -> None:
    frames = [load_split(name) for name in ["train", "val", "test"]]
    frame = pd.concat(frames, ignore_index=True)
    segment_lengths = pd.Series([len(tokenize(text)) for text in frame["text"]])
    char_lengths = frame["text"].str.len()

    spam_tokens = Counter()
    ham_tokens = Counter()
    for text, label in zip(frame["text"], frame["label"]):
        counter = spam_tokens if label == "spam" else ham_tokens
        counter.update(tokenize(text))
    spam_total = sum(spam_tokens.values())
    ham_total = sum(ham_tokens.values())
    vocabulary = set(spam_tokens) | set(ham_tokens)

    def indicator(score_sign: int, n: int = 12):
        rows = []
        for token in vocabulary:
            if token in STOPWORDS or not any(character.isalnum() for character in token):
                continue
            if token.isdigit() and len(token) < 4:
                continue
            total_count = spam_tokens[token] + ham_tokens[token]
            if total_count < 20:
                continue
            score = np.log((spam_tokens[token] + 1) / (spam_total + 1)) - np.log(
                (ham_tokens[token] + 1) / (ham_total + 1)
            )
            rows.append((token, score, total_count))
        rows.sort(key=lambda item: item[1], reverse=score_sign > 0)
        return rows[:n]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    ax = axes[0, 0]
    counts = frame["label"].value_counts().reindex(["ham", "spam"])
    bars = ax.bar(
        ["正常短信 (ham)", "垃圾短信 (spam)"],
        counts.values,
        color=[COLORS["ham"], COLORS["spam"]],
        width=0.6,
    )
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 80,
            f"{count:,}\n({count / len(frame):.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, counts.max() * 1.22)
    ax.set_ylabel("样本数")
    ax.set_title("(a) 类别分布（去重后）")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[0, 1]
    bins = np.arange(0, 81, 2)
    ax.hist(
        segment_lengths[frame["label"] == "ham"],
        bins=bins,
        density=True,
        alpha=0.55,
        color=COLORS["ham"],
        label="ham",
    )
    ax.hist(
        segment_lengths[frame["label"] == "spam"],
        bins=bins,
        density=True,
        alpha=0.55,
        color=COLORS["spam"],
        label="spam",
    )
    ax.set_xlim(0, 80)
    ax.set_xlabel("token 长度（截断至 80）")
    ax.set_ylabel("密度")
    ax.set_title("(b) token 长度分布")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1, 0]
    top_spam = indicator(1)
    labels = [item[0] for item in top_spam][::-1]
    values = [item[1] for item in top_spam][::-1]
    ax.barh(labels, values, color=COLORS["spam"], alpha=0.85)
    ax.set_xlabel("log odds（spam 相对 ham）")
    ax.set_title("(c) 最具垃圾短信指示性的 token")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1, 1]
    top_ham = indicator(-1)
    labels = [item[0] for item in top_ham][::-1]
    values = [item[1] for item in top_ham][::-1]
    ax.barh(labels, values, color=COLORS["ham"], alpha=0.85)
    ax.set_xlabel("log odds（spam 相对 ham）")
    ax.set_title("(d) 最具正常短信指示性的 token")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    fig.subplots_adjust(hspace=0.35, wspace=0.32)
    save(fig, "fig01_dataset_overview.png")


def make_training_curves() -> None:
    hybrid_path = ROOT / "artifacts" / "metrics" / "hybrid_nw_seed42_metrics.json"
    transformer_path = ROOT / "artifacts" / "metrics" / "distilbert_seed42_metrics.json"
    hybrid = json.loads(hybrid_path.read_text(encoding="utf-8"))
    transformer = json.loads(transformer_path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2), sharex="col")
    for column, (name, data) in enumerate(
        [("HybridSpamNet", hybrid), ("DistilBERT", transformer)]
    ):
        history = data["history"]
        epochs = [item["epoch"] for item in history]
        ax = axes[0, column]
        ax.plot(epochs, [item["train_loss"] for item in history], marker="o", label="训练损失")
        ax.plot(epochs, [item["val_loss"] for item in history], marker="s", label="验证损失")
        ax.set_title(f"{name}：损失曲线")
        ax.set_xlabel("epoch")
        ax.set_ylabel("交叉熵损失")
        ax.set_xticks(epochs)
        ax.grid(linestyle="--", alpha=0.3)
        ax.legend(frameon=False)

        ax = axes[1, column]
        ax.plot(
            epochs,
            [item["val_f1_05"] for item in history],
            marker="o",
            label="验证 F1 @ 0.5",
        )
        ax.plot(
            epochs,
            [item["val_f1_tuned"] for item in history],
            marker="s",
            label="验证 F1 @ 调优阈值",
        )
        ax.set_title(f"{name}：验证集 F1")
        ax.set_xlabel("epoch")
        ax.set_ylabel("F1")
        ax.set_xticks(epochs)
        ax.set_ylim(0.85, 1.0)
        ax.grid(linestyle="--", alpha=0.3)
        ax.legend(frameon=False, loc="lower right")
        ax.axvline(data["best_epoch"], color="#999999", linestyle=":", linewidth=1)
    fig.subplots_adjust(hspace=0.34, wspace=0.25)
    save(fig, "fig03_training_curves.png")


def make_model_comparison() -> None:
    results = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    wanted = {
        "MultinomialNB": "NB",
        "LogisticRegression (char)": "LR (char)",
        "LinearSVC (char)": "LinearSVC (char)",
        "TextCNN": "TextCNN",
        "BiGRU-Attention": "BiGRU-Attn",
        "HybridSpamNet": "HybridSpamNet",
        "DistilBERT": "DistilBERT",
        "Ensemble (LinearSVC + DistilBERT)": "Ensemble",
    }
    rows = [model for model in results["models"] if model["name"] in wanted]
    rows = sorted(rows, key=lambda model: model["test"]["f1"]["mean"], reverse=True)
    labels = [wanted[model["name"]] for model in rows]
    families = [model["family"] for model in rows]
    colors = [COLORS[family] for family in families]
    f1 = [model["test"]["f1"]["mean"] for model in rows]
    f1_std = [model["test"]["f1"]["std"] for model in rows]
    pr = [model["test"]["pr_auc"]["mean"] for model in rows]
    pr_std = [model["test"]["pr_auc"]["std"] for model in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True)
    y = np.arange(len(rows))
    for ax, values, stds, title, xlim in [
        (axes[0], f1, f1_std, "测试集 F1", (0.90, 1.03)),
        (axes[1], pr, pr_std, "测试集 PR-AUC", (0.95, 1.03)),
    ]:
        ax.barh(y, values, xerr=stds, color=colors, alpha=0.9, capsize=3, height=0.62)
        for idx, (value, std) in enumerate(zip(values, stds)):
            ax.text(value + std + 0.004, idx, f"{value:.4f}", va="center", fontsize=9)
        ax.set_xlim(*xlim)
        ax.set_title(title)
        ax.set_xlabel("分数")
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    from matplotlib.patches import Patch

    legend = [
        Patch(facecolor=COLORS["classical"], label="线性/概率基线"),
        Patch(facecolor=COLORS["self_built_neural"], label="自建神经网络"),
        Patch(facecolor=COLORS["pretrained_transformer"], label="预训练 Transformer"),
        Patch(facecolor=COLORS["fusion"], label="模型融合"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=4,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle("不同模型的测试集表现（误差线为多随机种子标准差）", y=1.02)
    fig.subplots_adjust(bottom=0.18)
    save(fig, "fig02_model_comparison.png")


def make_roc_pr() -> None:
    test = load_split("test")
    datasets = {
        "LinearSVC (char)": pd.read_csv(
            ROOT / "artifacts" / "predictions" / "ensemble_test.csv"
        )["prob_svc_calibrated"].to_numpy(),
        "DistilBERT": pd.read_csv(
            ROOT / "artifacts" / "predictions" / "ensemble_test.csv"
        )["prob_distilbert"].to_numpy(),
        "Ensemble": pd.read_csv(
            ROOT / "artifacts" / "predictions" / "ensemble_test.csv"
        )["prob_ensemble"].to_numpy(),
        "TextCNN": pd.read_csv(
            ROOT / "artifacts" / "predictions" / "textcnn_seed42_test.csv"
        )["prob_spam"].to_numpy(),
    }
    y = test["label_id"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1))
    palette = {
        "LinearSVC (char)": COLORS["classical"],
        "DistilBERT": COLORS["pretrained_transformer"],
        "Ensemble": COLORS["fusion"],
        "TextCNN": COLORS["self_built_neural"],
    }
    for name, score in datasets.items():
        fpr, tpr, _ = roc_curve(y, score)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.4f})", color=palette[name])
        precision, recall, _ = precision_recall_curve(y, score)
        axes[1].plot(
            recall,
            precision,
            label=f"{name} (AP={average_precision_score(y, score):.4f})",
            color=palette[name],
        )
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#BBBBBB", linewidth=1)
    axes[0].set_xlabel("假正率 (FPR)")
    axes[0].set_ylabel("真正率 (TPR)")
    axes[0].set_title("ROC 曲线（测试集）")
    axes[1].axhline(y.mean(), linestyle="--", color="#BBBBBB", linewidth=1)
    axes[1].set_xlabel("召回率")
    axes[1].set_ylabel("精确率")
    axes[1].set_title("Precision-Recall 曲线（测试集）")
    for ax in axes:
        ax.grid(linestyle="--", alpha=0.25)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "fig04_roc_pr.png")


def make_confusion() -> None:
    results = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    ensemble = next(
        model
        for model in results["models"]
        if model["name"] == "Ensemble (LinearSVC + DistilBERT)"
    )
    metrics = ensemble["test"]
    matrix = np.array(
        [
            [metrics["tn"]["mean"], metrics["fp"]["mean"]],
            [metrics["fn"]["mean"], metrics["tp"]["mean"]],
        ]
    )
    matrix = matrix.astype(int)
    fig, ax = plt.subplots(figsize=(5.7, 5.0))
    image = ax.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            value = matrix[row, column]
            ax.text(
                column,
                row,
                f"{value}\n({value / matrix.sum():.1%})",
                ha="center",
                va="center",
                color="white" if value > matrix.max() * 0.55 else "#222222",
                fontsize=14,
            )
    ax.set_xticks([0, 1], ["预测正常", "预测垃圾"])
    ax.set_yticks([0, 1], ["真实正常", "真实垃圾"])
    ax.set_title("最终融合模型混淆矩阵（测试集，n=774）")
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "fig05_confusion_matrix.png")


def make_threshold_curve() -> None:
    val = pd.read_csv(ROOT / "artifacts" / "predictions" / "ensemble_val.csv")
    y = val["label_id"].to_numpy()
    probability = val["prob_ensemble"].to_numpy()
    thresholds = np.linspace(0.05, 0.95, 181)
    f1_values, precision_values, recall_values = [], [], []
    for threshold in thresholds:
        prediction = (probability >= threshold).astype(int)
        tp = np.sum((prediction == 1) & (y == 1))
        fp = np.sum((prediction == 1) & (y == 0))
        fn = np.sum((prediction == 0) & (y == 1))
        f1_values.append(2 * tp / max(1, 2 * tp + fp + fn))
        precision_values.append(tp / max(1, tp + fp))
        recall_values.append(tp / max(1, tp + fn))
    selected = float(val["threshold"].iloc[0])
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(thresholds, f1_values, label="F1", linewidth=2)
    ax.plot(thresholds, precision_values, label="精确率", linestyle="--")
    ax.plot(thresholds, recall_values, label="召回率", linestyle="--")
    ax.axvline(selected, color="#E45756", linestyle=":", label=f"选定的阈值={selected:.3f}")
    ax.set_xlabel("判定阈值")
    ax.set_ylabel("分数")
    ax.set_title("融合模型在验证集上的阈值曲线")
    ax.set_ylim(0.75, 1.005)
    ax.grid(linestyle="--", alpha=0.3)
    ax.legend(frameon=False, loc="lower left")
    save(fig, "fig06_threshold_curve.png")


def make_char_weights() -> None:
    model = joblib.load(ROOT / "artifacts" / "checkpoints" / "best_baseline.joblib")
    features = model.named_steps["features"]
    if hasattr(features, "named_steps") and "tfidf" in features.named_steps:
        vectorizer = features.named_steps["tfidf"]
    else:
        vectorizer = features
    names = vectorizer.get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    # char_wb 3-5grams contain leading/trailing spaces and therefore duplicate
    # the same visible n-gram; aggregate these before plotting.
    aggregated: dict[str, float] = {}
    for name, coefficient in zip(names, coefficients):
        clean = str(name).strip()
        if len(clean) < 2 or "<" in clean or ">" in clean:
            continue
        aggregated[clean] = aggregated.get(clean, 0.0) + float(coefficient)
    items = sorted(aggregated.items(), key=lambda item: item[1])
    top_negative = items[:12]
    top_positive = items[-12:][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    for ax, items, title, color in [
        (axes[0], top_negative[::-1], "对正常短信贡献最大的字符 n-gram", COLORS["ham"]),
        (axes[1], top_positive[::-1], "对垃圾短信贡献最大的字符 n-gram", COLORS["spam"]),
    ]:
        labels = [item[0] for item in items]
        values = [item[1] for item in items]
        ax.barh(labels, values, color=color, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("LinearSVC 系数")
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "fig07_char_ngram_weights.png")


def add_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#777777",
    fontsize: float = 9.5,
):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.2,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=COLORS["ink"],
    )
    return patch


def arrow(ax, start, end, color="#555555", style="-|>", connectionstyle="arc3,rad=0.0"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=12,
            linewidth=1.2,
            color=color,
            connectionstyle=connectionstyle,
            shrinkA=2,
            shrinkB=2,
        )
    )


def make_final_architecture() -> None:
    config_path = ROOT / "artifacts" / "metrics" / "ensemble_config.json"
    if config_path.exists():
        fusion_config = json.loads(config_path.read_text(encoding="utf-8"))
        weight_svc = fusion_config["fusion"]["weight_svc"]
        threshold = fusion_config["fusion"]["threshold"]
    else:
        weight_svc, threshold = 0.65, 0.48
    fig, ax = plt.subplots(figsize=(13.2, 8.3))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    add_box(ax, 5.0, 7.6, 3.0, 0.6, "输入短信文本", "#EFEFEF", fontsize=11)
    ax.text(0.45, 6.9, "字符 n-gram 分支", fontsize=9.5, color="#2F5597", fontweight="bold")
    ax.text(6.05, 6.9, "预训练 Transformer 分支", fontsize=9.5, color="#C55A11", fontweight="bold")
    add_box(ax, 0.4, 5.8, 3.0, 0.8, "字符预处理\nNFKC / 小写 / URL·邮箱·长数字", "#DDEBF7", fontsize=9)
    add_box(
        ax,
        6.0,
        5.8,
        3.2,
        0.8,
        "DistilBERT 分词\nWordPiece, max_len=160",
        "#FCE4D6",
        fontsize=9,
    )
    add_box(
        ax,
        0.4,
        4.3,
        3.0,
        0.9,
        "字符 TF-IDF\n3–5-gram，50,000 维",
        "#DDEBF7",
        fontsize=9.5,
    )
    add_box(ax, 6.0, 4.3, 3.2, 0.9, "DistilBERT-base\n6 层，768 维，66.96M 参数", "#FCE4D6", fontsize=9.2)
    add_box(ax, 0.4, 2.8, 3.0, 0.9, "LinearSVC\nC=0.5，class_weight=balanced", "#DDEBF7", fontsize=9.2)
    add_box(ax, 6.0, 2.8, 3.2, 0.9, "分类头\n[CLS] 向量 → 2 类 logits", "#FCE4D6", fontsize=9.2)
    add_box(ax, 0.4, 1.4, 3.0, 0.75, "Platt 概率校准\n验证集拟合", "#DDEBF7", fontsize=9)
    add_box(ax, 6.0, 1.4, 3.2, 0.75, "Softmax\n输出垃圾短信概率", "#FCE4D6", fontsize=9)
    add_box(
        ax,
        9.6,
        2.7,
        2.9,
        1.2,
        f"加权概率融合\n${weight_svc:.2f}\\,p_{{SVC}}+{1 - weight_svc:.2f}\\,p_{{BERT}}$\n权重在验证集选择",
        "#E4DFEC",
        fontsize=9.5,
    )
    add_box(
        ax,
        9.6,
        1.25,
        2.9,
        0.75,
        f"阈值 {threshold:.3f}\n输出：正常短信 / 垃圾短信",
        "#F2F2F2",
        fontsize=9.5,
    )
    # input and branch arrows
    arrow(ax, (5.0, 7.6), (3.4, 6.6))
    arrow(ax, (8.0, 7.6), (7.6, 6.6))
    arrow(ax, (1.9, 5.8), (1.9, 5.2))
    arrow(ax, (7.6, 5.8), (7.6, 5.2))
    arrow(ax, (1.9, 4.3), (1.9, 3.7))
    arrow(ax, (7.6, 4.3), (7.6, 3.7))
    arrow(ax, (1.9, 2.8), (1.9, 2.15))
    arrow(ax, (7.6, 2.8), (7.6, 2.15))
    arrow(ax, (3.4, 1.78), (9.6, 3.1), connectionstyle="arc3,rad=-0.10")
    arrow(ax, (9.2, 1.78), (9.6, 2.9), connectionstyle="arc3,rad=0.10")
    arrow(ax, (11.05, 2.7), (11.05, 2.0))
    ax.text(4.9, 0.55, "训练集拟合两个分支；验证集用于概率校准、融合权重和阈值选择；测试集只评估一次。", fontsize=9, color="#555555")
    ax.set_title("最终融合模型：字符 TF-IDF–LinearSVC + DistilBERT 概率融合", fontsize=14, pad=10)
    save(fig, "fig08_final_architecture.png")


def make_hybrid_architecture() -> None:
    fig, ax = plt.subplots(figsize=(14.2, 6.2))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 6.1)
    ax.axis("off")
    add_box(ax, 0.2, 2.55, 1.5, 1.0, "输入\n短信 token", "#EFEFEF", fontsize=9.5)
    add_box(ax, 2.0, 2.55, 2.0, 1.0, "词嵌入层\n128 维", "#DDEBF7", fontsize=9.5)
    ax.text(4.35, 5.0, "TextCNN 分支", fontsize=9.5, color="#2F5597", fontweight="bold")
    add_box(ax, 4.4, 3.9, 2.2, 0.9, "多尺度卷积\nk=2,3,4,5", "#DDEBF7", fontsize=9.2)
    add_box(ax, 6.9, 3.9, 2.4, 0.9, "ReLU + 全局\n最大池化 → 512 维", "#DDEBF7", fontsize=9.0)
    ax.text(4.35, 3.0, "BiGRU-注意力分支", fontsize=9.5, color="#C55A11", fontweight="bold")
    add_box(ax, 4.4, 1.6, 2.2, 0.9, "双向 GRU\nhidden=128", "#FCE4D6", fontsize=9.2)
    add_box(ax, 6.9, 1.6, 2.4, 0.9, "加性注意力池化\n→ 256 维", "#FCE4D6", fontsize=9.0)
    add_box(ax, 9.8, 2.35, 1.7, 1.3, "特征拼接\n512 + 256\n= 768 维", "#E4DFEC", fontsize=9.2)
    add_box(ax, 11.9, 2.55, 2.1, 1.0, "FC 256 → ReLU\n→ Dropout 0.5\n→ FC 2", "#F2F2F2", fontsize=9.0)
    arrow(ax, (1.7, 3.05), (2.0, 3.05))
    arrow(ax, (4.0, 3.35), (4.4, 4.15))
    arrow(ax, (4.0, 2.75), (4.4, 2.15))
    arrow(ax, (6.6, 4.35), (6.9, 4.35))
    arrow(ax, (6.6, 2.05), (6.9, 2.05))
    arrow(ax, (9.3, 4.35), (9.8, 3.45), connectionstyle="arc3,rad=-0.08")
    arrow(ax, (9.3, 2.05), (9.8, 2.7), connectionstyle="arc3,rad=0.08")
    arrow(ax, (11.5, 3.0), (11.9, 3.0))
    ax.text(0.4, 0.45, "参数量约 1.06M。TextCNN 分支建模局部 n-gram，BiGRU-注意力分支建模长距离上下文与关键 token。", fontsize=9, color="#555555")
    ax.set_title("自建混合模型：TextCNN + BiGRU + 注意力池化", fontsize=14, pad=10)
    save(fig, "fig09_hybrid_architecture.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="*",
        default=["all"],
        choices=[
            "all",
            "dataset",
            "curves",
            "comparison",
            "roc",
            "confusion",
            "threshold",
            "weights",
            "final_arch",
            "hybrid_arch",
        ],
    )
    args = parser.parse_args()
    selected = set(args.only)
    if "all" in selected:
        selected = {
            "dataset",
            "curves",
            "comparison",
            "roc",
            "confusion",
            "threshold",
            "weights",
            "final_arch",
            "hybrid_arch",
        }
    if "dataset" in selected:
        make_dataset_overview()
    if "curves" in selected:
        make_training_curves()
    if "comparison" in selected:
        make_model_comparison()
    if "roc" in selected:
        make_roc_pr()
    if "confusion" in selected:
        make_confusion()
    if "threshold" in selected:
        make_threshold_curve()
    if "weights" in selected:
        make_char_weights()
    if "final_arch" in selected:
        make_final_architecture()
    if "hybrid_arch" in selected:
        make_hybrid_architecture()


if __name__ == "__main__":
    main()
