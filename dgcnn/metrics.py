"""
Loss and evaluation metrics for the C3AM DGCNN experiments.
"""

from typing import Dict
import numpy as np
import torch


def build_confusion(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> np.ndarray:
    """Build a confusion matrix from predicted and ground-truth labels."""
    confusion = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.long,
    )

    for target, prediction in zip(labels, predictions):
        confusion[target.long(), prediction.long()] += 1

    return confusion.cpu().numpy()


def compute_all_metrics(
    confusion: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute overall accuracy, macro metrics, and mean IoU."""
    eps = 1e-12

    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted_count = confusion.sum(axis=0).astype(np.float64)
    total = confusion.sum().astype(np.float64)

    overall_acc = true_positive.sum() / (total + eps)
    per_class_acc = true_positive / (support + eps)
    macro_acc = np.nanmean(per_class_acc)

    precision_per_class = true_positive / (predicted_count + eps)
    recall_per_class = true_positive / (support + eps)
    f1_per_class = (
        2 * true_positive
        / (
            2 * true_positive
            + (predicted_count - true_positive)
            + (support - true_positive)
            + eps
        )
    )

    precision_macro = np.nanmean(precision_per_class)
    recall_macro = np.nanmean(recall_per_class)
    f1_macro = np.nanmean(f1_per_class)

    false_positive = predicted_count - true_positive
    false_negative = support - true_positive
    union = true_positive + false_positive + false_negative
    iou_per_class = true_positive / (union + eps)
    miou = np.nanmean(iou_per_class)

    return {
        "overall_acc": overall_acc,
        "per_class_acc": per_class_acc,
        "macro_acc": macro_acc,
        "precision_per_class": precision_per_class,
        "recall_per_class": recall_per_class,
        "f1_per_class": f1_per_class,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "iou_per_class": iou_per_class,
        "miou": miou,
    }


def class_balanced_weights(
    all_labels: torch.Tensor,
    num_classes: int,
    beta: float = 0.999,
) -> torch.Tensor:
    """Compute class-balanced weights based on effective sample counts."""
    counts = torch.bincount(
        all_labels,
        minlength=num_classes,
    ).float()

    effective_num = 1.0 - torch.pow(beta, counts)
    weights = (1.0 - beta) / (effective_num + 1e-8)
    weights[counts == 0] = 0.0
    weights = num_classes * weights / (weights.sum() + 1e-8)

    return weights


def soft_iou_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Differentiable mean-IoU loss."""
    probabilities = torch.softmax(logits, dim=1)

    one_hot = torch.zeros_like(probabilities).scatter_(
        1,
        target.unsqueeze(1),
        1.0,
    )

    intersection = (probabilities * one_hot).sum(dim=0)
    predicted_sum = probabilities.sum(dim=0)
    target_sum = one_hot.sum(dim=0)
    union = predicted_sum + target_sum - intersection

    iou = (intersection + eps) / (union + eps)
    return 1.0 - iou.mean()
