#!/usr/bin/env python3
"""Tune decision thresholds on a validation set and (optionally) evaluate on test.

This is meant to make F1/precision/recall reporting consistent across models.

Inputs are per-example probabilities and targets saved from any baseline runner:
  - probs: torch .pt (Tensor [N,C]) or numpy .npy/.npz
  - targets: torch .pt (Tensor [N,C]) or numpy .npy/.npz

Targets may include -1 values for "uncertain" or "missing" labels. You can choose
how to handle them via --uncertainty-handling.

Outputs a JSON file containing:
  - per-class thresholds (or a single global threshold)
  - validation metrics at tuned thresholds
  - optional test metrics at tuned thresholds
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from lib.io import load_tensor


def _apply_uncertainty_policy(targets: torch.Tensor, policy: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (bin_targets, mask) where mask indicates which entries to score."""
    if policy == "ignore":
        mask = targets != -1
        bin_targets = torch.where(mask, (targets > 0).float(), torch.tensor(0.0))
        return bin_targets, mask
    if policy == "positive":
        bin_targets = (targets > 0).float()
        mask = torch.ones_like(bin_targets, dtype=torch.bool)
        return bin_targets, mask
    if policy == "negative":
        bin_targets = (targets >= 1).float()
        mask = torch.ones_like(bin_targets, dtype=torch.bool)
        return bin_targets, mask
    raise ValueError("uncertainty_handling must be one of {'positive','negative','ignore'}")


def _f1_for_threshold(
    probs: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, threshold: float
) -> float:
    eps = 1e-8
    preds = (probs >= threshold).float()
    tp = (preds * targets * mask).sum()
    fp = (preds * (1.0 - targets) * mask).sum()
    fn = ((1.0 - preds) * targets * mask).sum()
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return float(f1.item())


def _best_threshold_for_class(
    probs_c: torch.Tensor,
    targets_c: torch.Tensor,
    mask_c: torch.Tensor,
    thresholds: torch.Tensor,
) -> Tuple[float, float]:
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds.tolist():
        f1 = _f1_for_threshold(probs_c, targets_c, mask_c, float(t))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


def _compute_micro_f1(
    probs: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, thresholds: torch.Tensor
) -> float:
    eps = 1e-8
    thr = thresholds.view(1, -1)
    preds = (probs >= thr).float()
    tp = (preds * targets * mask).sum()
    fp = (preds * (1.0 - targets) * mask).sum()
    fn = ((1.0 - preds) * targets * mask).sum()
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return float(f1.item())


def _threshold_grid(grid_steps: int, include_endpoints: bool) -> torch.Tensor:
    if grid_steps < 2:
        raise ValueError("--grid-steps must be >= 2")
    if include_endpoints:
        return torch.linspace(0.0, 1.0, steps=grid_steps)
    # avoid exactly 0/1 to reduce degenerate behavior
    return torch.linspace(0.0, 1.0, steps=grid_steps + 2)[1:-1]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune thresholds on a validation set.")
    parser.add_argument("--val-probs", type=Path, required=True, help="Validation probabilities tensor [N,C].")
    parser.add_argument("--val-targets", type=Path, required=True, help="Validation targets tensor [N,C].")
    parser.add_argument("--test-probs", type=Path, default=None, help="Optional test probabilities tensor [N,C].")
    parser.add_argument("--test-targets", type=Path, default=None, help="Optional test targets tensor [N,C].")
    parser.add_argument(
        "--label-names-json",
        type=Path,
        default=None,
        help="Optional JSON list of label names (length C) for nicer output.",
    )
    parser.add_argument(
        "--uncertainty-handling",
        choices=["positive", "negative", "ignore"],
        default="negative",
        help="How to treat -1 targets: positive, negative, or ignore (mask).",
    )
    parser.add_argument(
        "--mode",
        choices=["per-class", "global"],
        default="per-class",
        help="Tune one threshold per class or a single global threshold.",
    )
    parser.add_argument(
        "--objective",
        choices=["micro_f1", "macro_f1"],
        default="micro_f1",
        help="Optimization target for global threshold (or for reporting).",
    )
    parser.add_argument("--grid-steps", type=int, default=201, help="Number of thresholds to scan in [0,1].")
    parser.add_argument(
        "--include-endpoints",
        action="store_true",
        help="Include thresholds exactly 0 and 1 in the scan.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON path for thresholds and metrics.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    val_probs = load_tensor(args.val_probs).float()
    val_targets_raw = load_tensor(args.val_targets).float()
    if val_probs.shape != val_targets_raw.shape:
        raise SystemExit(f"Shape mismatch: val_probs {tuple(val_probs.shape)} vs val_targets {tuple(val_targets_raw.shape)}")

    test_probs = load_tensor(args.test_probs).float() if args.test_probs else None
    test_targets_raw = load_tensor(args.test_targets).float() if args.test_targets else None
    if (test_probs is None) ^ (test_targets_raw is None):
        raise SystemExit("--test-probs and --test-targets must be provided together.")
    if test_probs is not None and test_targets_raw is not None and test_probs.shape != test_targets_raw.shape:
        raise SystemExit(
            f"Shape mismatch: test_probs {tuple(test_probs.shape)} vs test_targets {tuple(test_targets_raw.shape)}"
        )

    label_names: Optional[List[str]] = None
    if args.label_names_json:
        loaded = json.loads(args.label_names_json.expanduser().read_text())
        if isinstance(loaded, list):
            label_names = [str(x) for x in loaded]

    bin_val_targets, val_mask = _apply_uncertainty_policy(val_targets_raw, args.uncertainty_handling)
    thresholds_grid = _threshold_grid(args.grid_steps, args.include_endpoints)
    num_classes = val_probs.shape[1]

    if args.mode == "global":
        best_t = 0.5
        best_obj = -1.0
        for t in thresholds_grid.tolist():
            thr_vec = torch.full((num_classes,), float(t))
            micro = _compute_micro_f1(val_probs, bin_val_targets, val_mask, thr_vec)
            if micro > best_obj:
                best_obj = micro
                best_t = float(t)
        thresholds = torch.full((num_classes,), best_t)
        per_class = {str(i): {"threshold": best_t} for i in range(num_classes)}
    else:
        thr_list = []
        per_class = {}
        for c in range(num_classes):
            t_c, f1_c = _best_threshold_for_class(
                val_probs[:, c],
                bin_val_targets[:, c],
                val_mask[:, c],
                thresholds_grid,
            )
            thr_list.append(t_c)
            key = label_names[c] if label_names and c < len(label_names) else str(c)
            per_class[key] = {"threshold": t_c, "val_f1": f1_c}
        thresholds = torch.tensor(thr_list, dtype=torch.float32)

    # Compute macro f1 on val with tuned thresholds
    val_f1s = []
    for c in range(num_classes):
        val_f1s.append(_f1_for_threshold(val_probs[:, c], bin_val_targets[:, c], val_mask[:, c], float(thresholds[c])))
    val_macro_f1 = float(np.mean(val_f1s)) if val_f1s else None
    val_micro_f1 = _compute_micro_f1(val_probs, bin_val_targets, val_mask, thresholds)

    payload: Dict[str, object] = {
        "mode": args.mode,
        "grid_steps": args.grid_steps,
        "include_endpoints": bool(args.include_endpoints),
        "uncertainty_handling": args.uncertainty_handling,
        "num_classes": num_classes,
        "thresholds": per_class,
        "val": {"micro_f1": val_micro_f1, "macro_f1": val_macro_f1},
    }

    if test_probs is not None and test_targets_raw is not None:
        bin_test_targets, test_mask = _apply_uncertainty_policy(test_targets_raw, args.uncertainty_handling)
        test_f1s = []
        for c in range(num_classes):
            test_f1s.append(_f1_for_threshold(test_probs[:, c], bin_test_targets[:, c], test_mask[:, c], float(thresholds[c])))
        test_macro_f1 = float(np.mean(test_f1s)) if test_f1s else None
        test_micro_f1 = _compute_micro_f1(test_probs, bin_test_targets, test_mask, thresholds)
        payload["test"] = {"micro_f1": test_micro_f1, "macro_f1": test_macro_f1}

    args.output.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.output.expanduser().write_text(json.dumps(payload, indent=2))
    print(f"[done] wrote {args.output}")


if __name__ == "__main__":
    main()
