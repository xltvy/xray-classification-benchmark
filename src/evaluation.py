"""
src/evaluation.py — Metrics, confusion matrices, and training-curve plots.

Responsibilities
----------------
* evaluate_model        – Full-pass evaluation returning all predictions,
                          labels, probabilities, and a classification report.
* plot_training_curves  – 4-panel figure: loss, accuracy, per-class train acc,
                          per-class val acc.
* plot_comparison       – 6-panel figure comparing baseline vs improved model
                          (loss, val acc, LR schedule, NORMAL stability,
                          per-class train, per-class val).
* plot_confusion_matrix – Heatmap of a 2×2 confusion matrix with percentage
                          annotations.
* plot_ablation_summary – Bar chart summarising the Val NORMAL minimum across
                          all ablation experiments.

All plot functions accept an optional ``save_path`` argument; when provided,
the figure is saved to that path before being returned.
"""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """Run inference on ``loader`` and return a metrics summary.

    Parameters
    ----------
    model : nn.Module
        A trained model in eval mode (this function sets eval internally).
    loader : DataLoader
        The DataLoader to evaluate on (typically the test loader).
    device : torch.device

    Returns
    -------
    results : dict with keys:
        ``predictions``     – np.ndarray of shape (N,)
        ``labels``          – np.ndarray of shape (N,)
        ``probabilities``   – np.ndarray of shape (N, num_classes)
        ``accuracy``        – float
        ``normal_accuracy`` – float
        ``pneumonia_accuracy`` – float
        ``confusion_matrix`` – np.ndarray of shape (2, 2)
        ``report``          – str (sklearn classification report)
    """
    model.eval()
    all_preds: list = []
    all_labels: list = []
    all_probs: list = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    preds = np.array(all_preds)
    labels = np.array(all_labels)
    probs = np.array(all_probs)

    accuracy = (preds == labels).mean()
    normal_mask = labels == 0
    pneumonia_mask = labels == 1
    normal_acc = (preds[normal_mask] == labels[normal_mask]).mean() if normal_mask.any() else 0.0
    pneumonia_acc = (preds[pneumonia_mask] == labels[pneumonia_mask]).mean() if pneumonia_mask.any() else 0.0

    cm = confusion_matrix(labels, preds)
    report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4)

    return {
        "predictions": preds,
        "labels": labels,
        "probabilities": probs,
        "accuracy": float(accuracy),
        "normal_accuracy": float(normal_acc),
        "pneumonia_accuracy": float(pneumonia_acc),
        "confusion_matrix": cm,
        "report": report,
    }


# ---------------------------------------------------------------------------
# Training-curve plots
# ---------------------------------------------------------------------------


def plot_training_curves(
    history: dict,
    title: str = "Training Curves",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """4-panel training-curve figure.

    Panels
    ------
    1. Training vs Validation Loss
    2. Training vs Validation Accuracy
    3. Training per-class accuracy (NORMAL, PNEUMONIA)
    4. Validation per-class accuracy (NORMAL, PNEUMONIA)

    Parameters
    ----------
    history : dict
        Dictionary with keys ``train_loss``, ``val_loss``, ``train_acc``,
        ``val_acc``, ``train_normal``, ``train_pneumonia``, ``val_normal``,
        ``val_pneumonia``.
    title : str
        Figure suptitle.
    save_path : str, optional
        If provided, the figure is saved to this path.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Loss
    axes[0, 0].plot(epochs, history["train_loss"], "b-o", label="Train", lw=2, ms=4)
    axes[0, 0].plot(epochs, history["val_loss"], "r-s", label="Val", lw=2, ms=4)
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Loss", fontweight="bold")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Overall accuracy
    axes[0, 1].plot(epochs, history["train_acc"], "b-o", label="Train", lw=2, ms=4)
    axes[0, 1].plot(epochs, history["val_acc"], "r-s", label="Val", lw=2, ms=4)
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].set_title("Accuracy", fontweight="bold")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Training per-class accuracy
    axes[1, 0].plot(epochs, history["train_normal"], "b-o", label="NORMAL", lw=2, ms=4)
    axes[1, 0].plot(epochs, history["train_pneumonia"], "r-s", label="PNEUMONIA", lw=2, ms=4)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].set_title("Train Per-Class Accuracy", fontweight="bold")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Validation per-class accuracy
    axes[1, 1].plot(epochs, history["val_normal"], "b-o", label="NORMAL", lw=2, ms=4)
    axes[1, 1].plot(epochs, history["val_pneumonia"], "r-s", label="PNEUMONIA", lw=2, ms=4)
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Accuracy")
    axes[1, 1].set_title("Val Per-Class Accuracy", fontweight="bold")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_comparison(
    history_baseline: dict,
    history_improved: dict,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """6-panel figure comparing baseline and improved model training runs.

    Panels
    ------
    1. Loss curves (both models)
    2. Validation accuracy over time
    3. Cosine Annealing LR schedule (improved model)
    4. Val NORMAL accuracy — stability comparison (key metric)
    5. Training per-class accuracy (both models)
    6. Val per-class accuracy (improved only)

    Parameters
    ----------
    history_baseline : dict
        History dict from the baseline training run.
    history_improved : dict
        History dict from the improved training run.
    save_path : str, optional
    """
    epochs_b = range(1, len(history_baseline["train_loss"]) + 1)
    epochs_i = range(1, len(history_improved["train_loss"]) + 1)

    fig, axes = plt.subplots(3, 2, figsize=(14, 16))

    # 1. Loss
    axes[0, 0].plot(epochs_b, history_baseline["train_loss"], "b--", label="Baseline Train", alpha=0.6)
    axes[0, 0].plot(epochs_b, history_baseline["val_loss"], "r--", label="Baseline Val", alpha=0.6)
    axes[0, 0].plot(epochs_i, history_improved["train_loss"], "b-", label="Improved Train", lw=2)
    axes[0, 0].plot(epochs_i, history_improved["val_loss"], "r-", label="Improved Val", lw=2)
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Training / Validation Loss", fontweight="bold")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # 2. Val accuracy
    axes[0, 1].plot(epochs_b, history_baseline["val_acc"], "r--", label="Baseline Val", alpha=0.6, lw=2)
    axes[0, 1].plot(epochs_i, history_improved["val_acc"], "r-", label="Improved Val", lw=2)
    axes[0, 1].axhline(
        y=history_baseline["val_acc"][-1], color="orange", linestyle=":",
        alpha=0.5, label=f"Baseline final: {history_baseline['val_acc'][-1]:.4f}"
    )
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].set_title("Validation Accuracy", fontweight="bold")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # 3. LR schedule (improved only)
    if history_improved.get("lr"):
        axes[1, 0].plot(epochs_i, history_improved["lr"], "g-", lw=2)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Learning Rate")
    axes[1, 0].set_title("Cosine Annealing LR Schedule", fontweight="bold")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].set_yscale("log")

    # 4. Val NORMAL stability
    axes[1, 1].plot(epochs_b, history_baseline["val_normal"], "r--",
                    label="Baseline", lw=2, marker="x", alpha=0.7, ms=4)
    axes[1, 1].plot(epochs_i, history_improved["val_normal"], "b-",
                    label="Improved", lw=2, marker="o", ms=4)
    axes[1, 1].axhline(y=0.85, color="g", linestyle=":", label="85 % threshold", alpha=0.5)
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("NORMAL Accuracy")
    axes[1, 1].set_title("Val NORMAL Accuracy — Stability", fontweight="bold")
    axes[1, 1].set_ylim([0, 1.05])
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    # Range annotations
    b_min = min(history_baseline["val_normal"])
    b_max = max(history_baseline["val_normal"])
    i_min = min(history_improved["val_normal"])
    i_max = max(history_improved["val_normal"])
    axes[1, 1].text(
        0.02, 0.02,
        f"Baseline:  [{b_min:.2%}, {b_max:.2%}]\n"
        f"Improved: [{i_min:.2%}, {i_max:.2%}]",
        transform=axes[1, 1].transAxes, fontsize=9,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    # 5. Training per-class
    axes[2, 0].plot(epochs_b, history_baseline["train_normal"], "b--", label="Baseline NORMAL", alpha=0.6)
    axes[2, 0].plot(epochs_b, history_baseline["train_pneumonia"], "r--", label="Baseline PNEUMONIA", alpha=0.6)
    axes[2, 0].plot(epochs_i, history_improved["train_normal"], "b-", label="Improved NORMAL", lw=2)
    axes[2, 0].plot(epochs_i, history_improved["train_pneumonia"], "r-", label="Improved PNEUMONIA", lw=2)
    axes[2, 0].set_xlabel("Epoch")
    axes[2, 0].set_ylabel("Accuracy")
    axes[2, 0].set_title("Training Per-Class Accuracy", fontweight="bold")
    axes[2, 0].legend()
    axes[2, 0].grid(alpha=0.3)

    # 6. Val per-class (improved only)
    axes[2, 1].plot(epochs_i, history_improved["val_normal"], "b-", marker="o",
                    label="NORMAL", lw=2, ms=4)
    axes[2, 1].plot(epochs_i, history_improved["val_pneumonia"], "r-", marker="o",
                    label="PNEUMONIA", lw=2, ms=4)
    axes[2, 1].set_xlabel("Epoch")
    axes[2, 1].set_ylabel("Accuracy")
    axes[2, 1].set_title("Val Per-Class Accuracy (Improved)", fontweight="bold")
    axes[2, 1].legend()
    axes[2, 1].grid(alpha=0.3)
    axes[2, 1].set_ylim([0, 1.05])

    fig.suptitle("Baseline vs Improved Model", fontsize=16, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Heatmap of a 2×2 confusion matrix with count and percentage annotations.

    Parameters
    ----------
    cm : np.ndarray of shape (2, 2)
    title : str
    save_path : str, optional
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Count"}, ax=ax,
    )
    # Add percentage annotations below the count
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm[i].sum() * 100
            ax.text(
                j + 0.5, i + 0.72, f"({pct:.1f} %)",
                ha="center", va="center", fontsize=9, color="gray",
            )

    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Ablation summary bar chart
# ---------------------------------------------------------------------------


def plot_ablation_summary(
    model_names: list[str],
    val_normal_mins: list[float],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Bar chart comparing Val NORMAL minimum accuracy across ablation runs.

    Val NORMAL minimum is the primary stability metric tracked in this study;
    a higher floor means the model never collapses into majority-class prediction
    for any epoch.

    Parameters
    ----------
    model_names : list[str]
        Labels for each bar (e.g. ["Baseline", "Aug Only", "ResNet Only", ...]).
    val_normal_mins : list[float]
        Corresponding minimum Val NORMAL accuracy values (in [0, 1]).
    save_path : str, optional
    """
    colors = ["#ff6b6b", "#74b9ff", "#55efc4", "#ffeaa7", "#0984e3"]
    colors = (colors * ((len(model_names) // len(colors)) + 1))[: len(model_names)]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(model_names, val_normal_mins, color=colors, alpha=0.85, edgecolor="black")
    ax.axhline(y=0.85, color="red", linestyle="--", alpha=0.5, label="85 % threshold")
    ax.set_ylabel("Val NORMAL Minimum Accuracy", fontsize=12, fontweight="bold")
    ax.set_xlabel("Model Configuration", fontsize=12, fontweight="bold")
    ax.set_title(
        "Ablation Study — Stability (Val NORMAL Minimum)", fontsize=14, fontweight="bold"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, val_normal_mins):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.2%}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
