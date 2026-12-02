"""Evaluation metrics and visualization utilities for SpamShield AI."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

CLASS_LABELS = ["ham", "spam"]


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    pos_label: str = "spam",
) -> dict[str, Any]:
    """Compute binary and overall classification metrics for spam detection."""
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS).tolist()
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        zero_division=0,
    )

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm,
        "confusion_matrix_labels": CLASS_LABELS,
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def save_confusion_matrix_plot(
    cm: list[list[int]] | np.ndarray,
    output_path: Path,
    title: str = "Test Set Confusion Matrix",
    labels: Sequence[str] = CLASS_LABELS,
) -> Path:
    """Save a formatted confusion matrix heatmap image using Matplotlib."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    matrix = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=150)
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=[lbl.upper() for lbl in labels],
        yticklabels=[lbl.upper() for lbl in labels],
        ylabel="Actual Class",
        xlabel="Predicted Class",
        title=title,
    )
    ax.title.set_fontsize(12)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(10)
    ax.yaxis.label.set_fontsize(10)

    threshold = matrix.max() / 2.0 if matrix.size > 0 else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > threshold else "#0f172a"
            ax.text(
                j,
                i,
                f"{matrix[i, j]:,}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_model_comparison_plot(
    comparison_rows: list[dict[str, Any]],
    output_path: Path,
    title: str = "Validation Model Performance Comparison",
) -> Path:
    """Save a grouped bar chart comparing candidate ML models."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_names = [row["model"] for row in comparison_rows]
    metrics = [
        ("accuracy", "Accuracy", "#2563eb"),
        ("precision", "Precision", "#0ea5e9"),
        ("recall", "Recall", "#f59e0b"),
        ("f1_score", "F1-Score", "#10b981"),
    ]

    x = np.arange(len(model_names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=150)
    for idx, (key, label, color) in enumerate(metrics):
        values = [float(row[key]) * 100.0 for row in comparison_rows]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, values, width=width, label=label, color=color, edgecolor="none")
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1e293b",
            )

    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, ncol=4, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
