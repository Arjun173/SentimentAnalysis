"""Evaluation metrics, classification reports, and confusion matrix visualization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import LABEL_NAMES


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_names: Sequence[str] = LABEL_NAMES,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted precision, recall, F1, per-class metrics, and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    label_ids = list(range(len(label_names)))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=label_ids, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=label_ids, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=label_ids, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_ids)

    per_class = {
        name: {
            "precision": float(per_p[idx]),
            "recall": float(per_r[idx]),
            "f1": float(per_f1[idx]),
            "support": int(per_sup[idx]),
        }
        for idx, name in enumerate(label_names)
    }

    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=label_ids,
        target_names=list(label_names),
        digits=4,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_text,
    }


def save_evaluation_artifacts(
    metrics: dict[str, Any],
    output_dir: str | Path,
    split_name: str = "test",
    label_names: Sequence[str] = LABEL_NAMES,
) -> tuple[Path, Path]:
    """Save JSON metrics and a confusion matrix heatmap PNG for a dataset split."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    metrics_path = target / f"{split_name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm = np.asarray(metrics["confusion_matrix"], dtype=int)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(label_names),
        yticklabels=list(label_names),
        ax=ax,
    )
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("True Sentiment")
    ax.set_title(
        f"BERT Sentiment Confusion Matrix ({split_name})\n"
        f"Acc: {metrics['accuracy']:.3f} | Macro F1: {metrics['macro_f1']:.3f}"
    )
    fig.tight_layout()

    cm_path = target / f"{split_name}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    return metrics_path, cm_path
