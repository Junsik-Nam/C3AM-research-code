"""
Evaluation utilities for the C3AM DGCNN experiments.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast

from metrics import build_confusion, compute_all_metrics


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    num_classes,
    use_amp=False,
):
    """Evaluate a model and return loss, metrics, and confusion matrix."""
    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    amp_enabled = bool(
        use_amp and device.type == "cuda"
    )

    with autocast(
        device_type="cuda",
        enabled=amp_enabled,
    ):
        for batch in loader:
            batch = batch.to(device)

            logits = model(
                batch.x,
                batch.batch,
            )

            loss = F.cross_entropy(
                logits,
                batch.y,
            )

            total_loss += loss.item()

            predictions = logits.argmax(dim=1)
            all_predictions.append(
                predictions.cpu()
            )
            all_labels.append(
                batch.y.cpu()
            )

    all_predictions = torch.cat(
        all_predictions
    )
    all_labels = torch.cat(
        all_labels
    )

    confusion = build_confusion(
        all_predictions,
        all_labels,
        num_classes,
    )

    metrics = compute_all_metrics(
        confusion
    )

    average_loss = total_loss / max(
        1,
        len(loader),
    )

    return average_loss, metrics, confusion


def plot_confusion_matrix(
    confusion_matrix,
    class_names=None,
    save_path="confusion_matrix.png",
):
    """Save raw and normalized confusion matrices."""
    num_classes = confusion_matrix.shape[0]

    if class_names is None:
        class_names = [
            f"Class_{i}"
            for i in range(num_classes)
        ]

    row_sums = (
        confusion_matrix.sum(axis=1)[:, np.newaxis]
        + 1e-8
    )
    normalized = (
        confusion_matrix.astype(float)
        / row_sums
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(20, 8),
    )

    ax1, ax2 = axes

    image1 = ax1.imshow(
        confusion_matrix,
        cmap="Blues",
        aspect="auto",
    )
    ax1.set_xticks(
        np.arange(num_classes)
    )
    ax1.set_yticks(
        np.arange(num_classes)
    )
    ax1.set_xticklabels(
        class_names,
        rotation=45,
        ha="right",
    )
    ax1.set_yticklabels(
        class_names
    )
    ax1.set_xlabel("Prediction")
    ax1.set_ylabel("Ground Truth")
    ax1.set_title(
        "Confusion Matrix (Raw Counts)"
    )

    for i in range(num_classes):
        for j in range(num_classes):
            ax1.text(
                j,
                i,
                int(confusion_matrix[i, j]),
                ha="center",
                va="center",
                fontsize=8,
            )

    plt.colorbar(
        image1,
        ax=ax1,
        label="Count",
    )

    image2 = ax2.imshow(
        normalized,
        cmap="RdYlGn",
        aspect="auto",
        vmin=0,
        vmax=1,
    )
    ax2.set_xticks(
        np.arange(num_classes)
    )
    ax2.set_yticks(
        np.arange(num_classes)
    )
    ax2.set_xticklabels(
        class_names,
        rotation=45,
        ha="right",
    )
    ax2.set_yticklabels(
        class_names
    )
    ax2.set_xlabel("Prediction")
    ax2.set_ylabel("Ground Truth")
    ax2.set_title(
        "Confusion Matrix (Normalized)"
    )

    for i in range(num_classes):
        for j in range(num_classes):
            ax2.text(
                j,
                i,
                f"{normalized[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )

    plt.colorbar(
        image2,
        ax=ax2,
        label="Proportion",
    )

    plt.tight_layout()
    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def to_serializable(obj):
    """Convert NumPy objects to standard Python objects for JSON export."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.complexfloating)):
        return float(obj)
    if isinstance(obj, (np.integer, np.signedinteger)):
        return int(obj)
    if isinstance(obj, dict):
        return {
            key: to_serializable(value)
            for key, value in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [
            to_serializable(value)
            for value in obj
        ]
    return obj


def save_metrics_json(
    metrics,
    output_path,
):
    """Save evaluation metrics as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            to_serializable(metrics),
            file,
            indent=2,
        )
