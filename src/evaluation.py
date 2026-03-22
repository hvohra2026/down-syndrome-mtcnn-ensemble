import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)


def save_training_history(history, output_path):
    metrics = ["accuracy", "loss", "roc_auc", "pr_auc"]
    plt.figure(figsize=(14, 8))

    for idx, metric in enumerate(metrics, start=1):
        plt.subplot(2, 2, idx)
        if metric in history.history:
            plt.plot(history.history[metric], label=f"train_{metric}")
        val_metric = f"val_{metric}"
        if val_metric in history.history:
            plt.plot(history.history[val_metric], label=val_metric)
        plt.title(metric)
        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def _save_confusion_matrix(cm, class_names, output_path, normalized=False):
    matrix = cm.astype(float)
    fmt = ".2f" if normalized else "d"
    title = "Normalized Confusion Matrix" if normalized else "Confusion Matrix"

    if normalized:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)

    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt=fmt, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def _save_roc_curve(y_true, y_prob, output_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return roc_auc


def _save_pr_curve(y_true, y_prob, output_path):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"PR AUC = {pr_auc:.4f}", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return pr_auc


def evaluate_binary_classifier(y_true, y_prob, class_names, output_dir, prefix, threshold=0.5):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    _save_confusion_matrix(cm, class_names, output_dir / f"{prefix}_confusion_matrix.png", normalized=False)
    _save_confusion_matrix(cm, class_names, output_dir / f"{prefix}_confusion_matrix_normalized.png", normalized=True)
    roc_auc = _save_roc_curve(y_true, y_prob, output_dir / f"{prefix}_roc_curve.png")
    pr_auc = _save_pr_curve(y_true, y_prob, output_dir / f"{prefix}_pr_curve.png")

    report_text = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    (output_dir / f"{prefix}_classification_report.txt").write_text(report_text, encoding="utf-8")

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "threshold": float(threshold),
        "confusion_matrix": cm.tolist(),
    }
    (output_dir / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pd.DataFrame({"y_true": y_true, "y_prob": y_prob, "y_pred": y_pred}).to_csv(
        output_dir / f"{prefix}_predictions.csv", index=False
    )
    return metrics


def save_cv_summary(metrics_df, output_dir, model_name):
    output_dir = Path(output_dir)
    metrics_df.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    summary = metrics_df.describe().transpose()
    summary.to_csv(output_dir / "cv_summary.csv")

    plot_columns = [col for col in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"] if col in metrics_df.columns]
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=metrics_df[plot_columns])
    plt.title(f"{model_name} Cross-Validation Metrics")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_dir / "cv_metric_boxplot.png", dpi=300, bbox_inches="tight")
    plt.close()
