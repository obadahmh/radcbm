#!/usr/bin/env python3
"""CBM label head trainer (flat layout)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.constants import OUTPUTS_ROOT
from lib.data import align_data, set_seed
from lib.metrics import compute_metrics
from lib.splits import read_split_map, split_tags_for
from lib.cbm import (
    CHEXPERT_LABELS,
    CBMHead,
    ConceptDataset,
    HierarchicalCBMHead,
    build_gates_from_regions as _build_gates_from_regions,
    build_region_targets,
    compute_auc_scores as _compute_auc_scores,
    effective_support_size,
    load_concept_names as _load_concept_names,
    load_labels,
    load_predictions,
    load_region_map,
    normality_concept_mask,
    masked_bce_with_logits,
)

try:  # optional progress bars
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None


def _progress_enabled() -> bool:
    flag = os.environ.get("SHOW_PROGRESS", "").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    return bool(getattr(sys.stderr, "isatty", lambda: False)())


def split_data(
    x: torch.Tensor, y: torch.Tensor, train_fraction: float, seed: int, region_targets: Optional[torch.Tensor] = None
) -> Tuple[Dataset, Dataset]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(x), generator=generator)
    pivot = max(1, int(len(indices) * train_fraction))
    train_idx = indices[:pivot]
    val_idx = indices[pivot:]
    if len(val_idx) == 0:
        raise RuntimeError("Validation split is empty; reduce train_fraction or provide more samples.")
    region_targets_train = region_targets[train_idx] if region_targets is not None else None
    region_targets_val = region_targets[val_idx] if region_targets is not None else None
    return (
        ConceptDataset(x[train_idx], y[train_idx], region_targets_train),
        ConceptDataset(x[val_idx], y[val_idx], region_targets_val),
    )


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    threshold: float,
    region_loss_weight: float = 0.0,
    clamp_gates: bool = False,
    *,
    label_l1: float = 0.0,
    label_ortho: float = 0.0,
    label_ortho_mode: str = "abs",
    uncertainty_handling: str = "ignore",
    selection_metric: str = "micro_f1",
) -> Tuple[Optional[dict], Optional[Dict[str, object]]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    region_criterion = nn.BCEWithLogitsLoss()
    best_state: Optional[dict] = None
    best_score = -1.0
    best_metrics: Optional[Dict[str, object]] = None
    patience = 0

    selection_metric_norm = str(selection_metric or "micro_f1").strip().lower()
    allowed_metrics = {"micro_f1", "auroc_macro", "loss"}
    if selection_metric_norm not in allowed_metrics:
        raise ValueError(f"selection_metric must be one of {sorted(allowed_metrics)}; got {selection_metric!r}")

    epoch_iter: Iterable[int] = range(1, epochs + 1)
    if tqdm is not None and _progress_enabled():
        epoch_iter = tqdm(epoch_iter, desc="epochs", unit="epoch")
    for epoch in epoch_iter:
        model.train()
        running_loss = 0.0
        train_iter: Iterable = train_loader
        if tqdm is not None and _progress_enabled():
            train_iter = tqdm(train_loader, desc=f"train {epoch}/{epochs}", unit="batch", leave=False)
        for batch in train_iter:
            if len(batch) == 3:
                x, y, region_targets = batch
            else:
                x, y = batch
                region_targets = None
            x = x.to(device)
            y = y.to(device)
            region_targets = region_targets.to(device) if region_targets is not None else None
            optimizer.zero_grad()
            outputs = model(x, region_targets=region_targets, clamp_regions=clamp_gates)
            if isinstance(outputs, tuple):
                label_logits = outputs[0]
                region_logits = outputs[1] if len(outputs) > 1 else None
            else:
                label_logits = outputs
                region_logits = None
            loss = masked_bce_with_logits(label_logits, y)
            if label_l1 > 0.0:
                label_head = getattr(model, "label_head", None)
                weight = getattr(label_head, "weight", None) if label_head is not None else None
                if isinstance(weight, torch.Tensor) and weight.numel() > 0:
                    loss = loss + float(label_l1) * weight.abs().mean()
            if label_ortho > 0.0:
                label_head = getattr(model, "label_head", None)
                weight = getattr(label_head, "weight", None) if label_head is not None else None
                if (
                    isinstance(weight, torch.Tensor)
                    and weight.ndim == 2
                    and weight.shape[0] > 1
                    and weight.shape[1] > 0
                ):
                    mode = str(label_ortho_mode or "abs").lower()
                    w = weight.abs() if mode == "abs" else weight
                    denom = w.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    w_norm = w / denom
                    gram = w_norm @ w_norm.t()
                    mask = ~torch.eye(gram.shape[0], dtype=torch.bool, device=gram.device)
                    off = gram[mask]
                    if off.numel() > 0:
                        loss = loss + float(label_ortho) * off.pow(2).mean()
            if region_targets is not None and region_logits is not None and region_loss_weight > 0.0:
                loss = loss + region_loss_weight * region_criterion(region_logits, region_targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        probs: List[torch.Tensor] = []
        targets: List[torch.Tensor] = []
        with torch.no_grad():
            val_iter: Iterable = val_loader
            if tqdm is not None and _progress_enabled():
                val_iter = tqdm(val_loader, desc=f"val {epoch}/{epochs}", unit="batch", leave=False)
            for batch in val_iter:
                if len(batch) == 3:
                    x, y, region_targets = batch
                else:
                    x, y = batch
                    region_targets = None
                x = x.to(device)
                region_targets = region_targets.to(device) if region_targets is not None else None
                outputs = model(x, region_targets=region_targets, clamp_regions=clamp_gates)
                if isinstance(outputs, tuple):
                    label_logits = outputs[0]
                else:
                    label_logits = outputs
                probs.append(torch.sigmoid(label_logits).cpu())
                targets.append(y)
        val_probs = torch.cat(probs)
        val_targets = torch.cat(targets)
        metrics = compute_metrics(val_probs, val_targets, threshold=threshold, uncertainty_handling=uncertainty_handling)
        mean_loss = running_loss / max(len(train_loader), 1)
        auroc = metrics.get("auroc_macro")
        auroc_str = f"{float(auroc):.4f}" if isinstance(auroc, (float, int)) else "None"
        print(f"[{epoch:03d}] loss={mean_loss:.4f} f1={metrics['micro_f1']:.4f} auroc={auroc_str}")

        if selection_metric_norm == "micro_f1":
            score = float(metrics["micro_f1"])
        elif selection_metric_norm == "auroc_macro":
            score = float(auroc) if isinstance(auroc, (float, int)) else -1.0
        else:  # loss
            score = -float(mean_loss)

        if score > best_score + 1e-4:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = dict(metrics)
            patience = 0
        else:
            patience += 1
            if patience >= 5:
                print(f"Early stopping at epoch {epoch}")
                break

    return best_state, best_metrics


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CBM label head.")
    parser.add_argument("--predictions", required=True, type=Path, help="JSONL of concept predictions.")
    parser.add_argument(
        "--extra-predictions",
        type=Path,
        default=None,
        help="Optional JSONL of additional feature vectors (same schema as --predictions) to concatenate.",
    )
    parser.add_argument(
        "--allow-missing-extra",
        action="store_true",
        help="If set, fill missing --extra-predictions rows with zeros instead of failing.",
    )
    parser.add_argument("--labels-csv", required=True, type=Path, help="CSV with study labels.")
    parser.add_argument("--study-id-column", default="study_id", help="Column name for study identifiers.")
    parser.add_argument("--label-columns", nargs="+", default=None, help="Label columns to use; defaults to CheXpert14.")
    parser.add_argument(
        "--split-csv",
        type=Path,
        required=True,
        help="CSV with study_id -> split labels (train/val/test). Required; random splitting is disabled.",
    )
    parser.add_argument("--split-column", default="split", help="Split column name in --split-csv.")
    parser.add_argument(
        "--subsample",
        type=float,
        default=1.0,
        help="Fraction of aligned examples to keep (applied before splitting).",
    )
    parser.add_argument(
        "--concept-index",
        type=Path,
        default=None,
        help="Optional concept_index.json (or equivalent) when --predictions points to a study_concepts*.jsonl.",
    )
    parser.add_argument(
        "--study-id-strip-prefix",
        type=str,
        default=None,
        help="If set, strip this prefix from study_id values in --predictions (e.g., 'mimic_cxr:study').",
    )
    parser.add_argument(
        "--region-map",
        type=Path,
        default=None,
        help=(
            "Optional JSON mapping concept indices -> region names for hierarchical gating. "
            "Format: {'concept_to_region': {'0': 'lung', ...}}; enables hierarchical head."
        ),
    )
    parser.add_argument(
        "--region-targets-npz",
        type=Path,
        default=None,
        help=(
            "Optional labels.npz (from concept_bank_pruning --emit-label-matrix --label-mode multi_assertion) "
            "to derive region targets from report-linked concept labels instead of predicted probabilities."
        ),
    )
    parser.add_argument(
        "--region-targets-mode",
        choices=["present", "mentioned"],
        default="present",
        help=(
            "How to derive region targets from --region-targets-npz: "
            "'present' uses assertion code==present; 'mentioned' uses code!=none."
        ),
    )
    parser.add_argument(
        "--gate-floor",
        type=float,
        default=0.1,
        help="Optional floor epsilon for region gates (soft-gating): gate = eps + (1-eps)*sigmoid(logit) (default: 0.1).",
    )
    parser.add_argument(
        "--gate-temperature",
        type=float,
        default=1.0,
        help="Optional temperature for region logits before sigmoid (default: 1.0).",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--label-l1",
        type=float,
        default=0.0,
        help="Optional L1 penalty (mean |W|) on the bias-free linear label head weights to encourage sparse explanations.",
    )
    parser.add_argument(
        "--label-ortho",
        type=float,
        default=0.0,
        help=(
            "Optional orthogonality penalty on the bias-free linear label head weights to discourage labels "
            "from relying on the same concepts. Implemented as mean squared cosine similarity between "
            "label weight patterns (computed on |W| by default)."
        ),
    )
    parser.add_argument(
        "--label-ortho-mode",
        choices=["abs", "signed"],
        default="abs",
        help="Whether --label-ortho is computed on |W| (abs) or raw W (signed).",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Sigmoid threshold for metrics.")
    parser.add_argument(
        "--selection-metric",
        choices=["micro_f1", "auroc_macro", "loss"],
        default="micro_f1",
        help="Metric used for early stopping / checkpoint selection (default: micro_f1).",
    )
    parser.add_argument(
        "--missing-label",
        choices=["zero", "ignore"],
        default="ignore",
        help="How to treat missing/blank labels in the CSV (default: ignore -> -1).",
    )
    parser.add_argument(
        "--uncertain-label",
        choices=["zero", "positive", "ignore"],
        default="ignore",
        help="How to treat CheXpert uncertain labels (-1) in the CSV (default: ignore -> -1).",
    )
    parser.add_argument(
        "--uncertainty-handling",
        choices=["positive", "negative", "ignore"],
        default="ignore",
        help="How to treat -1 targets in metric computation (default: ignore).",
    )
    parser.add_argument(
        "--uncertainty-mode",
        choices=("zero", "positive"),
        default=None,
        help="DEPRECATED: equivalent to --uncertain-label {zero|positive} and --missing-label zero.",
    )
    parser.add_argument(
        "--normalize-ids",
        action="store_true",
        help="Normalize study IDs before aligning predictions/labels (e.g., strip 'study' prefix and leading zeros).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_ROOT / "cbm")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and only evaluate a provided --checkpoint on val/test splits.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to a checkpoint (state_dict) to load when using --eval-only (e.g., OUTPUTS_ROOT/.../best_model.pt).",
    )
    parser.add_argument(
        "--region-loss-weight",
        type=float,
        default=1.0,
        help="Weight for region gate supervision when --region-map is provided (set to 0 to disable).",
    )
    parser.add_argument(
        "--clamp-gates",
        dest="clamp_gates",
        action="store_true",
        default=True,
        help="Clamp region gates with derived region targets to suppress implausible activations.",
    )
    parser.add_argument(
        "--no-clamp-gates",
        dest="clamp_gates",
        action="store_false",
        help="Disable gate clamping; use predicted gates only.",
    )
    return parser.parse_args(argv)


def _apply_deprecated_uncertainty_mode(args: argparse.Namespace) -> None:
    if args.uncertainty_mode is None:
        return
    args.uncertain_label = args.uncertainty_mode
    args.missing_label = "zero"


def evaluate_label_head(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    *,
    uncertainty_handling: str,
) -> Dict[str, object]:
    probs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                x, y, region_targets = batch
            else:
                x, y = batch
                region_targets = None
            x = x.to(device)
            region_targets = region_targets.to(device) if region_targets is not None else None
            out = model(x, region_targets=region_targets, clamp_regions=False)
            label_logits = out[0] if isinstance(out, tuple) else out
            probs.append(torch.sigmoid(label_logits).cpu())
            targets.append(y)
    probs_t = torch.cat(probs)
    targets_t = torch.cat(targets)
    return compute_metrics(probs_t, targets_t, threshold=threshold, uncertainty_handling=uncertainty_handling)


def _subsample(
    ids: List[str],
    x: torch.Tensor,
    y: torch.Tensor,
    fraction: float,
    seed: int,
    region_targets: Optional[torch.Tensor] = None,
) -> Tuple[List[str], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if fraction >= 1.0:
        return ids, x, y, region_targets
    if fraction <= 0.0:
        raise ValueError("subsample must be > 0.0 when provided.")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(x), generator=generator)
    keep = max(1, int(len(indices) * fraction))
    keep_idx = indices[:keep]
    keep_ids = [ids[i] for i in keep_idx.tolist()]
    keep_regions = region_targets[keep_idx] if region_targets is not None else None
    return keep_ids, x[keep_idx], y[keep_idx], keep_regions


def evaluate_region_head(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    clamp_gates: bool,
) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, Dict[str, float]]], Optional[Dict[str, object]]]:
    """Evaluate region head metrics (micro F1 and AUROC/AUPRC) if region targets are present."""
    region_probs: List[torch.Tensor] = []
    region_targets: List[torch.Tensor] = []
    concept_inputs: List[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            if len(batch) != 3:
                continue  # no region targets
            x, _y, reg_targets = batch
            x = x.to(device)
            reg_targets = reg_targets.to(device)
            outputs = model(x, region_targets=reg_targets, clamp_regions=clamp_gates)
            if isinstance(outputs, tuple):
                region_logits = outputs[1] if len(outputs) > 1 else None
                region_probs_batch = outputs[2] if len(outputs) > 2 else None
            else:
                region_logits = None
                region_probs_batch = None
            if region_probs_batch is None and region_logits is not None:
                region_probs_batch = torch.sigmoid(region_logits)
            if region_probs_batch is None:
                continue
            region_probs.append(region_probs_batch.cpu())
            region_targets.append(reg_targets.cpu())
            concept_inputs.append(x.cpu())
    if not region_probs or not region_targets:
        return None, None, None
    probs_tensor = torch.cat(region_probs)
    targets_tensor = torch.cat(region_targets)
    plausibility = None
    if concept_inputs:
        concept_tensor = torch.cat(concept_inputs)
        # Build gates per concept using region probs and mapping if available on model
        mapping = getattr(model, "concept_to_region", None)
        if mapping is not None:
            mapping = mapping.detach().cpu()
            gates = _build_gates_from_regions(concept_tensor, probs_tensor, mapping)
            active = concept_tensor > threshold
            implausible = active & (gates < threshold)
            active_count = active.sum().item()
            implaus_count = implausible.sum().item()
            plausibility = {
                "implausible": implaus_count,
                "active": active_count,
                "implausible_rate": implaus_count / max(active_count, 1),
            }
    return (
        compute_metrics(probs_tensor, targets_tensor, threshold=threshold),
        _compute_auc_scores(probs_tensor, targets_tensor),
        plausibility,
    )


def compute_intervention_effects(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    concept_to_region: Sequence[int],
    region_names: Optional[List[str]],
) -> Optional[Dict[str, object]]:
    """Approximate per-concept intervention effect (zeroing the concept) on label logits."""
    weight = getattr(model, "label_head", None)
    if weight is None or not hasattr(weight, "weight"):
        return None
    weight_abs = weight.weight.detach().cpu().abs()  # [num_labels, num_concepts]
    mapping = torch.tensor(concept_to_region, dtype=torch.long)
    effect_sum = torch.zeros(weight_abs.shape[1])
    count = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                x, _y, _reg = batch
            else:
                x, _y = batch
            x = x.to(device)
            outputs = model(x, region_targets=None, clamp_regions=False)
            if isinstance(outputs, tuple):
                label_logits = outputs[0]
                region_logits = outputs[1] if len(outputs) > 1 else None
                region_probs = outputs[2] if len(outputs) > 2 else None
            else:
                label_logits = outputs
                region_logits = None
                region_probs = None
            if region_probs is None and region_logits is not None:
                region_probs = torch.sigmoid(region_logits)
            if region_probs is None:
                gates = torch.ones_like(x)
            else:
                gates = _build_gates_from_regions(x, region_probs, mapping.to(x.device))
            gated_x = x * gates
            # effect per concept: sum over labels of |w| * gated_x
            effect_batch = (gated_x.unsqueeze(1) * weight_abs.to(gated_x.device).unsqueeze(0)).sum(dim=1)
            effect_sum += effect_batch.sum(dim=0).cpu()
            count += gated_x.shape[0]
    if count == 0:
        return None
    effect_mean = effect_sum / float(count)
    per_region = {}
    for r_idx in mapping.unique().tolist():
        if r_idx < 0:
            continue
        mask = mapping == r_idx
        if mask.any():
            region_name = region_names[r_idx] if region_names and r_idx < len(region_names) else str(r_idx)
            per_region[region_name] = effect_mean[mask].mean().item()
    top_k = min(10, len(effect_mean))
    top_vals, top_idx = torch.topk(effect_mean, k=top_k)
    return {
        "mean_effect": effect_mean.mean().item(),
        "per_region_mean_effect": per_region,
        "top_concepts": [{"index": int(i), "effect": float(v)} for i, v in zip(top_idx, top_vals)],
    }


def split_by_csv(
    ids: List[str],
    x: torch.Tensor,
    y: torch.Tensor,
    split_csv: Path,
    id_column: str,
    split_column: str,
    quiet: bool = False,
    region_targets: Optional[torch.Tensor] = None,
    normalize_id: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[Dataset, Dataset, Optional[Dataset], int]:
    split_map = read_split_map(split_csv, id_column, split_column, normalize_id=normalize_id)
    train_tags = split_tags_for("train")
    val_tags = split_tags_for("val")
    test_tags = split_tags_for("test")

    train_indices: List[int] = []
    val_indices: List[int] = []
    test_indices: List[int] = []
    skipped = 0
    for idx, sid in enumerate(ids):
        split = split_map.get(sid)
        if split is None:
            skipped += 1
            continue
        split_norm = str(split).strip().lower()
        if split_norm in train_tags:
            train_indices.append(idx)
        elif split_norm in val_tags:
            val_indices.append(idx)
        elif split_norm in test_tags:
            test_indices.append(idx)
        else:
            skipped += 1

    if not train_indices:
        raise RuntimeError("No training samples found after applying --split-csv.")
    if not val_indices:
        raise RuntimeError("No validation samples found after applying --split-csv.")
    if not quiet:
        print(
            f"[info] split via {split_csv}: train={len(train_indices)} val={len(val_indices)} test={len(test_indices)} skipped={skipped}"
        )
    train_regions = region_targets[train_indices] if region_targets is not None else None
    val_regions = region_targets[val_indices] if region_targets is not None else None
    test_regions = region_targets[test_indices] if region_targets is not None and test_indices else None
    test_ds: Optional[Dataset] = None
    if test_indices:
        test_ds = ConceptDataset(x[test_indices], y[test_indices], test_regions)
    return (
        ConceptDataset(x[train_indices], y[train_indices], train_regions),
        ConceptDataset(x[val_indices], y[val_indices], val_regions),
        test_ds,
        skipped,
    )


def train_main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    _apply_deprecated_uncertainty_mode(args)
    set_seed(args.seed)

    label_columns = args.label_columns or list(CHEXPERT_LABELS)
    concept_names = _load_concept_names(args.concept_index) if args.concept_index else None
    pred_ids, pred_tensor = load_predictions(
        args.predictions,
        concept_names=concept_names,
        study_id_strip_prefix=args.study_id_strip_prefix,
    )
    label_ids, label_tensor = load_labels(
        args.labels_csv,
        args.study_id_column,
        label_columns,
        missing_mode=args.missing_label,
        uncertain_mode=args.uncertain_label,
    )
    normalize_id_fn = None
    if args.normalize_ids:
        from lib.ids import normalize_study_id

        normalize_id_fn = normalize_study_id

    aligned_ids, x, y = align_data(
        pred_ids,
        pred_tensor,
        label_ids,
        label_tensor,
        normalize_id=normalize_id_fn,
    )
    if args.extra_predictions is not None:
        extra_ids, extra_tensor = load_predictions(
            args.extra_predictions,
            concept_names=None,
            study_id_strip_prefix=args.study_id_strip_prefix,
        )
        extra_map: Dict[str, int] = {}
        collisions: Dict[str, List[str]] = {}
        for idx, sid in enumerate(extra_ids):
            key = normalize_id_fn(sid) if normalize_id_fn is not None else sid
            if key is None:
                continue
            if normalize_id_fn is not None:
                collisions.setdefault(key, []).append(sid)
            if key not in extra_map:
                extra_map[key] = int(idx)
        if normalize_id_fn is not None:
            dup_keys = [k for k, sources in collisions.items() if len(sources) > 1]
            if dup_keys:
                sample = {k: collisions[k][:3] for k in dup_keys[:5]}
                raise RuntimeError(f"Duplicate extra prediction IDs after normalization: {sample}")

        extra_rows: List[torch.Tensor] = []
        missing: List[str] = []
        extra_dim = int(extra_tensor.shape[1])
        for sid in aligned_ids:
            idx = extra_map.get(sid)
            if idx is None:
                missing.append(sid)
                extra_rows.append(torch.zeros(extra_dim, dtype=extra_tensor.dtype))
            else:
                extra_rows.append(extra_tensor[int(idx)])
        if missing and not bool(args.allow_missing_extra):
            raise RuntimeError(
                f"Missing extra features for {len(missing)} aligned studies (sample={missing[:10]}). "
                "Regenerate --extra-predictions or pass --allow-missing-extra."
            )
        x_extra = torch.stack(extra_rows)
        x = torch.cat([x, x_extra], dim=1)

    concept_to_region: Optional[List[int]] = None
    region_names: Optional[List[str]] = None
    num_regions = 0
    region_targets: Optional[torch.Tensor] = None
    if args.region_map:
        region_names, concept_to_region = load_region_map(args.region_map, x.shape[1])
        num_regions = len(region_names)
        if num_regions == 0:
            concept_to_region = None
        else:
            include_mask = None
            if concept_names is not None and len(concept_names) <= x.shape[1]:
                include_mask = [True] * int(x.shape[1])
                # Exclude extra concatenated features from region targets by default:
                # region targets are meant to reflect *SNOMED concept* evidence, while extra features are gated.
                if args.extra_predictions is not None and len(concept_names) < int(x.shape[1]):
                    tail = int(x.shape[1]) - int(len(concept_names))
                    for i in range(int(len(concept_names)), int(x.shape[1])):
                        include_mask[i] = False
                    print(f"[info] excluding {tail} extra features from region targets")

                normality_mask = normality_concept_mask(concept_names)
                if any(normality_mask):
                    for i, flag in enumerate(normality_mask):
                        if i < len(include_mask) and flag:
                            include_mask[i] = False
                    print(f"[info] excluding {sum(normality_mask)} normality concepts from region targets")
            if args.region_targets_npz is not None:
                import numpy as np  # type: ignore

                data = np.load(args.region_targets_npz.expanduser(), allow_pickle=True)
                if "labels" not in data or "study_ids" not in data:
                    raise RuntimeError(f"--region-targets-npz missing required keys: {args.region_targets_npz}")
                codes = data["labels"]
                if codes.ndim != 2:
                    raise RuntimeError(f"--region-targets-npz labels must be 2D: {args.region_targets_npz}")
                npz_ids = [str(s) for s in data["study_ids"].tolist()]
                # Convert to binary concept indicators.
                if str(args.region_targets_mode) == "mentioned":
                    concept_bin = (codes != 0).astype(np.float32, copy=False)
                else:  # present
                    concept_bin = (codes == 3).astype(np.float32, copy=False)

                # Align to aligned_ids (already normalized/stripped).
                id_to_row: Dict[str, int] = {}
                for i, sid in enumerate(npz_ids):
                    if args.study_id_strip_prefix and sid.startswith(args.study_id_strip_prefix):
                        sid_norm = sid[len(args.study_id_strip_prefix) :].strip()
                    else:
                        sid_norm = sid.strip()
                    if normalize_id_fn is not None:
                        sid_norm = normalize_id_fn(sid_norm) or sid_norm
                    if sid_norm not in id_to_row:
                        id_to_row[sid_norm] = int(i)

                rows = []
                missing = []
                for sid in aligned_ids:
                    ridx = id_to_row.get(sid)
                    if ridx is None:
                        missing.append(sid)
                        continue
                    rows.append(concept_bin[int(ridx)])
                if missing:
                    raise RuntimeError(
                        f"--region-targets-npz missing {len(missing)} aligned study IDs (sample={missing[:10]})."
                    )
                concept_targets = torch.from_numpy(np.asarray(rows, dtype=np.float32))
                # Pad with zeros for any extra dims in x.
                if concept_targets.shape[1] < x.shape[1]:
                    pad = int(x.shape[1]) - int(concept_targets.shape[1])
                    concept_targets = torch.cat([concept_targets, torch.zeros((concept_targets.shape[0], pad))], dim=1)
                if concept_targets.shape[1] != x.shape[1]:
                    raise RuntimeError("Region target concept dim mismatch after padding.")
                region_targets = build_region_targets(concept_targets, concept_to_region, num_regions, include_mask=include_mask)
                print(f"[info] region targets from npz ({args.region_targets_mode}) via {args.region_targets_npz}")
            else:
                region_targets = build_region_targets(x, concept_to_region, num_regions, include_mask=include_mask)

    aligned_ids, x, y, region_targets = _subsample(aligned_ids, x, y, args.subsample, args.seed, region_targets)

    train_ds, val_ds, test_ds, skipped = split_by_csv(
        aligned_ids,
        x,
        y,
        args.split_csv,
        args.study_id_column,
        args.split_column,
        False,
        region_targets,
        normalize_id=normalize_id_fn,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size) if test_ds is not None else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if concept_to_region is not None:
        model = HierarchicalCBMHead(
            x.shape[1],
            y.shape[1],
            concept_to_region=concept_to_region,
            num_regions=num_regions,
            dropout=args.dropout,
            gate_floor=args.gate_floor,
            gate_temperature=args.gate_temperature,
        ).to(device)
    else:
        model = CBMHead(x.shape[1], y.shape[1], dropout=args.dropout).to(device)
    best_state: Optional[dict] = None
    best_metrics: Optional[Dict[str, object]] = None
    if args.eval_only:
        if args.checkpoint is None:
            raise SystemExit("--eval-only requires --checkpoint.")
        state = torch.load(args.checkpoint.expanduser(), map_location="cpu")
        # accept either raw state_dict or {"model": state_dict}
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        if not isinstance(state, dict):
            raise SystemExit(f"Unsupported checkpoint format at {args.checkpoint}")
        model.load_state_dict(state, strict=False)
        model = model.to(device).eval()
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        best_state, best_metrics = train(
            model,
            train_loader,
            val_loader,
            args.epochs,
            args.lr,
            device,
            args.threshold,
            region_loss_weight=args.region_loss_weight if concept_to_region is not None else 0.0,
            clamp_gates=args.clamp_gates,
            label_l1=args.label_l1,
            label_ortho=args.label_ortho,
            label_ortho_mode=args.label_ortho_mode,
            uncertainty_handling=args.uncertainty_handling,
            selection_metric=args.selection_metric,
        )

    args.output_dir.expanduser().mkdir(parents=True, exist_ok=True)
    region_eval_metrics: Optional[Dict[str, float]] = None
    region_auc: Optional[Dict[str, Dict[str, float]]] = None
    region_plausibility: Optional[Dict[str, object]] = None
    region_test_metrics: Optional[Dict[str, float]] = None
    region_test_auc: Optional[Dict[str, Dict[str, float]]] = None
    region_test_plausibility: Optional[Dict[str, object]] = None
    intervention_summary: Optional[Dict[str, object]] = None
    explanation_support: Optional[Dict[str, float]] = None
    if best_state:
        model.load_state_dict(best_state)
        if not args.eval_only:
            torch.save(best_state, args.output_dir / "best_model.pt")
    label_eval_metrics = evaluate_label_head(
        model,
        val_loader,
        device,
        args.threshold,
        uncertainty_handling=args.uncertainty_handling,
    )
    label_test_metrics = None
    if test_loader is not None:
        label_test_metrics = evaluate_label_head(
            model,
            test_loader,
            device,
            args.threshold,
            uncertainty_handling=args.uncertainty_handling,
        )
    if concept_to_region is not None and region_targets is not None:
        region_eval_metrics, region_auc, region_plausibility = evaluate_region_head(
            model,
            val_loader,
            device,
            args.threshold,
            args.clamp_gates,
        )
        if test_loader is not None:
            region_test_metrics, region_test_auc, region_test_plausibility = evaluate_region_head(
                model,
                test_loader,
                device,
                args.threshold,
                args.clamp_gates,
            )
        intervention_summary = compute_intervention_effects(model, val_loader, device, concept_to_region, region_names)
    label_head = getattr(model, "label_head", None)
    weight = getattr(label_head, "weight", None) if label_head is not None else None
    if isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.numel() > 0:
        ess = effective_support_size(weight.detach().cpu())
        explanation_support = {
            "ess_mean": float(ess.mean().item()),
            "ess_std": float(ess.std(unbiased=False).item()) if ess.numel() > 1 else 0.0,
        }
    best_micro_f1 = None
    if best_metrics is not None:
        micro = best_metrics.get("micro_f1")
        best_micro_f1 = float(micro) if isinstance(micro, (float, int)) else None
    best_selection_score = None
    if best_metrics is not None:
        sel = best_metrics.get(str(args.selection_metric))
        best_selection_score = float(sel) if isinstance(sel, (float, int)) else None
    with (args.output_dir / "cbm_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "best_micro_f1": best_micro_f1,
                "selection_metric": str(args.selection_metric),
                "best_selection_score": best_selection_score,
                "seed": int(args.seed),
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "test_samples": len(test_ds) if test_ds is not None else 0,
                "label_columns": list(label_columns),
                "label_metrics": label_eval_metrics,
                "test_label_metrics": label_test_metrics,
                "region_metrics": region_eval_metrics,
                "region_auc": region_auc,
                "region_plausibility": region_plausibility,
                "test_region_metrics": region_test_metrics if concept_to_region is not None else None,
                "test_region_auc": region_test_auc if concept_to_region is not None else None,
                "test_region_plausibility": region_test_plausibility if concept_to_region is not None else None,
                "intervention_summary": intervention_summary,
                "explanation_support": explanation_support,
                "clamp_gates": bool(args.clamp_gates),
                "region_loss_weight": args.region_loss_weight if concept_to_region is not None else 0.0,
                "gate_floor": float(args.gate_floor) if concept_to_region is not None else 0.0,
                "gate_temperature": float(args.gate_temperature) if concept_to_region is not None else 1.0,
                "label_l1": float(args.label_l1),
                "label_ortho": float(args.label_ortho),
                "label_ortho_mode": str(args.label_ortho_mode),
                "missing_label": args.missing_label,
                "uncertain_label": args.uncertain_label,
                "uncertainty_handling": args.uncertainty_handling,
                "eval_only": bool(args.eval_only),
                "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
                "skipped": int(skipped),
            },
            handle,
            indent=2,
        )
    if args.eval_only:
        print("[done] eval-only metrics written.")
    else:
        if best_metrics is None:
            print("[warn] no best checkpoint selected; check training logs.")
        else:
            metric = str(args.selection_metric)
            val = best_metrics.get(metric)
            try:
                val_str = f"{float(val):.4f}"
            except Exception:
                val_str = str(val)
            print(f"[done] selected checkpoint by {metric}={val_str}")


if __name__ == "__main__":
    train_main(sys.argv[1:])
