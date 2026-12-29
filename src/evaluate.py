"""Model evaluation: Accuracy, Precision, Recall, F1, Confusion Matrix, and Grad-CAM plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.config import (
    CLASSIFICATION_REPORT_JSON_PATH,
    CLASSIFICATION_REPORT_TXT_PATH,
    CONFUSION_MATRIX_PATH,
    GRADCAM_SAMPLES_PATH,
    MODEL_COMPARISON_PATH,
    TRAINING_HISTORY_PATH,
)
from src.data_prep import denormalize_tensor
from src.gradcam import GradCAM
from src.models import get_gradcam_target_layer
from src.recommendations import format_class_label


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (y_true, y_pred, y_probs)."""
    model.eval()
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_targets.extend(targets.numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs.append(probs.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.empty((0, 0))
    return np.array(all_targets), np.array(all_preds), probs_arr


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Calculate Accuracy, Precision, Recall, F1-score, and full classification report."""
    acc = float(accuracy_score(y_true, y_pred))
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_txt = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    return {
        "accuracy": acc,
        "precision_weighted": float(precision_w),
        "recall_weighted": float(recall_w),
        "f1_weighted": float(f1_w),
        "precision_macro": float(precision_m),
        "recall_macro": float(recall_m),
        "f1_macro": float(f1_m),
        "report_dict": report_dict,
        "report_text": report_txt,
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: Path = CONFUSION_MATRIX_PATH,
    title: str = "Plant Disease Confusion Matrix",
) -> Path:
    """Plot and save a clean annotated confusion matrix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = confusion_matrix(y_true, y_pred)
    readable_names = [format_class_label(c) for c in class_names]

    fig_size = max(8, min(20, int(len(class_names) * 0.85)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.82), dpi=150)
    sns.heatmap(
        cm_arr,
        annot=len(class_names) <= 15,
        fmt="d",
        cmap="YlGn",
        xticklabels=readable_names,
        yticklabels=readable_names,
        ax=ax,
        cbar_kws={"label": "Sample Count"},
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.xticks(rotation=38, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def save_training_history(
    history: dict[str, list[float]],
    output_path: Path = TRAINING_HISTORY_PATH,
    title: str = "Training & Validation Curves",
) -> Path:
    """Save loss and accuracy curves across epochs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#2d6a4f")
    ax1.plot(epochs, history["val_loss"], marker="s", label="Val Loss", color="#d97706")
    ax1.set_title("Cross-Entropy Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="Train Accuracy", color="#1b4332")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], marker="s", label="Val Accuracy", color="#0284c7")
    ax2.set_title("Classification Accuracy (%)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def save_model_comparison(
    comparison_rows: list[dict[str, Any]],
    output_path: Path = MODEL_COMPARISON_PATH,
) -> Path:
    """Plot Baseline CNN vs Transfer Learning model metrics side by side."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [row["display_name"] for row in comparison_rows]
    metrics_keys = [
        ("accuracy", "Accuracy"),
        ("precision_weighted", "Precision"),
        ("recall_weighted", "Recall"),
        ("f1_weighted", "F1-Score"),
    ]

    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)

    colors = ["#1b4332", "#2d6a4f", "#40916c", "#74c69d"]
    for idx, (key, title) in enumerate(metrics_keys):
        vals = [row[key] * 100 for row in comparison_rows]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=title, color=colors[idx])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("Score (%)")
    ax.set_title("Baseline CNN vs Transfer Learning Performance", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def save_gradcam_gallery(
    model: nn.Module,
    architecture: str,
    loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    output_path: Path = GRADCAM_SAMPLES_PATH,
    max_samples: int = 6,
) -> Path:
    """Generate and save a gallery of Grad-CAM visual explanations on test samples."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_layer = get_gradcam_target_layer(model, architecture)
    gradcam = GradCAM(model, target_layer)

    collected: list[tuple[np.ndarray, np.ndarray, str, str, float]] = []
    try:
        seen_classes: set[int] = set()
        for inputs, targets in loader:
            for i in range(inputs.size(0)):
                label_idx = int(targets[i].item())
                if label_idx in seen_classes and len(seen_classes) < len(class_names):
                    continue
                seen_classes.add(label_idx)
                single_tensor = inputs[i : i + 1].to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(single_tensor), dim=1)
                    pred_idx = int(probs.argmax(dim=1).item())
                    conf = float(probs[0, pred_idx].item())

                orig_rgb = denormalize_tensor(inputs[i])
                cam_res = gradcam.generate(single_tensor, orig_rgb, class_idx=pred_idx, alpha=0.45)
                collected.append(
                    (
                        orig_rgb,
                        cam_res.overlay_uint8,
                        format_class_label(class_names[label_idx]),
                        format_class_label(class_names[pred_idx]),
                        conf,
                    )
                )
                if len(collected) >= max_samples:
                    break
            if len(collected) >= max_samples:
                break
    finally:
        gradcam.close()

    rows = len(collected)
    fig, axes = plt.subplots(rows, 2, figsize=(8.5, max(3, rows * 2.6)), dpi=150)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (orig, overlay, true_lbl, pred_lbl, conf) in enumerate(collected):
        axes[row_idx, 0].imshow(orig)
        axes[row_idx, 0].set_title(f"Original | True: {true_lbl}", fontsize=8.5)
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(overlay)
        axes[row_idx, 1].set_title(f"Grad-CAM | Pred: {pred_lbl} ({conf * 100:.1f}%)", fontsize=8.5)
        axes[row_idx, 1].axis("off")

    fig.suptitle("Grad-CAM Model Attention Gallery", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def evaluate_and_export(
    model: nn.Module,
    architecture: str,
    test_loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    history: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Run full evaluation suite and save classification report, confusion matrix, and Grad-CAM gallery."""
    y_true, y_pred, _ = collect_predictions(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred, class_names)

    CLASSIFICATION_REPORT_TXT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLASSIFICATION_REPORT_TXT_PATH.write_text(metrics["report_text"], encoding="utf-8")
    CLASSIFICATION_REPORT_JSON_PATH.write_text(
        json.dumps(metrics["report_dict"], indent=2), encoding="utf-8"
    )

    save_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        output_path=CONFUSION_MATRIX_PATH,
        title=f"Confusion Matrix ({architecture})",
    )
    if history:
        save_training_history(
            history,
            output_path=TRAINING_HISTORY_PATH,
            title=f"Training History ({architecture})",
        )
    save_gradcam_gallery(
        model=model,
        architecture=architecture,
        loader=test_loader,
        class_names=class_names,
        device=device,
        output_path=GRADCAM_SAMPLES_PATH,
    )
    return metrics
