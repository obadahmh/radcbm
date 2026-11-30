import torch

from lib.metrics import compute_metrics


def test_compute_metrics_uncertainty_positive_promotes_minus_one():
    probs = torch.tensor([[0.9], [0.8], [0.1]], dtype=torch.float32)
    targets = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float32)

    pos = compute_metrics(probs, targets, threshold=0.5, uncertainty_handling="positive")
    neg = compute_metrics(probs, targets, threshold=0.5, uncertainty_handling="negative")

    # If -1 is treated as positive, AUROC should be 0.5 for this constructed example.
    assert pos["auroc_macro"] == 0.5
    # If -1 is treated as negative, AUROC should be 0.0 for this constructed example.
    assert neg["auroc_macro"] == 0.0


def test_compute_metrics_uncertainty_ignore_all_missing_does_not_crash():
    probs = torch.tensor([[0.9], [0.2]], dtype=torch.float32)
    targets = torch.tensor([[-1.0], [-1.0]], dtype=torch.float32)

    out = compute_metrics(probs, targets, threshold=0.5, uncertainty_handling="ignore")
    assert out["auroc_macro"] is None
    assert out["auroc_per_class"] == [None]
    assert out["auprc_macro"] is None
    assert out["auprc_per_class"] == [None]
