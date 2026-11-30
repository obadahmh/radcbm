"""Tiny metric helpers."""
from __future__ import annotations

from typing import Dict, Union, List, Optional

import numpy as np

import torch


def compute_metrics(
    probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: Union[float, torch.Tensor] = 0.5,
    uncertainty_handling: str = "positive",
) -> Dict[str, Union[float, List[Optional[float]]]]:
    """Compute micro precision/recall/F1 for multi-label predictions and AUROC.

    Args:
        probs: Predicted probabilities/logits in [0, 1], shape (N, C).
        targets: Ground-truth labels (can include -1 for uncertain), shape (N, C).
        threshold: Decision threshold for precision/recall/F1.
        uncertainty_handling:
            - "positive": treat uncertain (-1) as positive.
            - "negative": treat uncertain (-1) as negative.
            - "ignore": drop uncertain examples per class when computing metrics.
    """
    eps = 1e-8
    # Handle uncertain labels {-1, 0, 1} according to policy.
    if uncertainty_handling == "positive":
        promoted = torch.where(targets == -1, torch.ones_like(targets), targets)
        bin_targets = (promoted > 0).float()
        mask = torch.ones_like(targets, dtype=torch.bool)
    elif uncertainty_handling == "negative":
        bin_targets = (targets >= 1).float()
        mask = torch.ones_like(targets, dtype=torch.bool)
    elif uncertainty_handling == "ignore":
        mask = targets != -1
        bin_targets = torch.where(mask, (targets > 0).float(), torch.zeros_like(targets))
    else:
        raise ValueError("uncertainty_handling must be one of {'positive','negative','ignore'}")
    thresh_tensor = threshold if isinstance(threshold, torch.Tensor) else torch.tensor(threshold)
    thresh_tensor = thresh_tensor.to(probs.device)
    preds = (probs >= thresh_tensor).float()

    if uncertainty_handling == "ignore":
        tp = (preds * bin_targets * mask).sum()
        fp = (preds * (1.0 - bin_targets) * mask).sum()
        fn = ((1.0 - preds) * bin_targets * mask).sum()
    else:
        tp = (preds * bin_targets).sum()
        fp = (preds * (1.0 - bin_targets)).sum()
        fn = ((1.0 - preds) * bin_targets).sum()

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)

    # AUROC/AUPRC per class (skips classes without both positives and negatives)
    per_class_auroc: List[Optional[float]] = []
    valid_auroc = []
    per_class_auprc: List[Optional[float]] = []
    valid_auprc = []
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score  # type: ignore
    except Exception:  # pragma: no cover - optional dependency
        roc_auc_score = None  # type: ignore
        average_precision_score = None  # type: ignore

    if roc_auc_score is not None and average_precision_score is not None:
        probs_np = probs.detach().cpu().numpy()
        targets_np = bin_targets.detach().cpu().numpy()
        mask_np = mask.detach().cpu().numpy()
        for c in range(probs_np.shape[1]):
            if uncertainty_handling == "ignore":
                keep = mask_np[:, c].astype(bool)
                if keep.sum() == 0:
                    per_class_auroc.append(None)
                    per_class_auprc.append(None)
                    continue
                y_true = targets_np[keep, c]
                y_score = probs_np[keep, c]
            else:
                y_true = targets_np[:, c]
                y_score = probs_np[:, c]
            if y_true.min() == y_true.max():  # all 0s or all 1s → AUROC undefined
                per_class_auroc.append(None)
                per_class_auprc.append(None)
                continue
            try:
                auc = float(roc_auc_score(y_true, y_score))
            except ValueError:
                # Handles unexpected label encodings (e.g., values outside {0,1} or multiclass)
                per_class_auroc.append(None)
                per_class_auprc.append(None)
                continue
            per_class_auroc.append(auc)
            valid_auroc.append(auc)
            try:
                ap = float(average_precision_score(y_true, y_score))
            except ValueError:
                per_class_auprc.append(None)
                continue
            per_class_auprc.append(ap)
            valid_auprc.append(ap)
    else:
        per_class_auroc = [None] * probs.shape[1]
        per_class_auprc = [None] * probs.shape[1]

    macro_auroc = float(np.mean(valid_auroc)) if valid_auroc else None
    macro_auprc = float(np.mean(valid_auprc)) if valid_auprc else None

    return {
        "micro_precision": precision.item(),
        "micro_recall": recall.item(),
        "micro_f1": f1.item(),
        "auroc_macro": macro_auroc,
        "auroc_per_class": per_class_auroc,
        "auprc_macro": macro_auprc,
        "auprc_per_class": per_class_auprc,
    }
