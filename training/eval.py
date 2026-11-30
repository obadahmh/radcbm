#!/usr/bin/env python3
"""Evaluate saved models (CBM or feature classifier)."""
from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.data import align_data, set_seed
from lib.cbm import (
    CBMHead,
    ConceptDataset,
    load_concept_names,
    load_labels,
    load_predictions,
)
from lib.io import load_tensor
from lib.metrics import compute_metrics
from lib.splits import load_split_ids
from training.train_classifier import Classifier


def _eval_cbm(args: argparse.Namespace) -> Dict[str, float]:
    set_seed(args.seed)
    normalize_id_fn = None
    if getattr(args, "normalize_ids", False):
        from lib.ids import normalize_study_id

        normalize_id_fn = normalize_study_id

    label_columns = args.label_columns or []
    concept_names = load_concept_names(args.concept_index) if args.concept_index else None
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

    if args.split_csv:
        allowed = load_split_ids(
            args.split_csv,
            args.study_id_column,
            args.split_column,
            args.split_target,
            normalize_id=normalize_id_fn,
        )
        if normalize_id_fn is None:
            keep_indices = [idx for idx, sid in enumerate(label_ids) if sid in allowed]
        else:
            keep_indices = []
            for idx, sid in enumerate(label_ids):
                key = normalize_id_fn(sid)
                if key is not None and key in allowed:
                    keep_indices.append(idx)
        if not keep_indices:
            raise RuntimeError(f"No labels matched split '{args.split_target}' from {args.split_csv}")
        label_ids = [label_ids[i] for i in keep_indices]
        label_tensor = label_tensor[keep_indices]

    _, x, y = align_data(pred_ids, pred_tensor, label_ids, label_tensor, normalize_id=normalize_id_fn)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CBMHead(x.shape[1], y.shape[1], dropout=args.dropout).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    state_dict = state.get("model", state) if isinstance(state, dict) else state
    model.load_state_dict(state_dict)
    model.eval()
    loader = DataLoader(ConceptDataset(x, y), batch_size=args.batch_size)
    probs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            probs.append(torch.sigmoid(model(features)).cpu())
            targets.append(labels)
    val_probs = torch.cat(probs)
    val_targets = torch.cat(targets)
    return compute_metrics(
        val_probs,
        val_targets,
        threshold=args.threshold,
        uncertainty_handling=args.uncertainty_handling,
    )


def _eval_classifier(args: argparse.Namespace) -> Dict[str, float]:
    defaults = {"concept": {"batch_size": 8, "lr": 1e-3}, "label": {"batch_size": 16, "lr": 2e-4}}
    batch_size = args.batch_size or defaults[args.mode]["batch_size"]
    set_seed(args.seed)
    features = load_tensor(args.features).float()
    labels = load_tensor(args.labels).float()
    if features.ndim != 2 or labels.ndim != 2:
        raise ValueError("features and labels must be 2D tensors.")
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same number of rows.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device)
    state_dict = state.get("model", state) if isinstance(state, dict) else state
    first_weight = next(iter(state_dict.values()))
    output_dim, input_dim = first_weight.shape
    model = Classifier(input_dim, output_dim, activation=args.activation).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    loader = DataLoader(TensorDataset(features, labels), batch_size=batch_size)
    probs, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            probs.append(torch.sigmoid(model(x)).cpu())
            targets.append(y)
    all_probs = torch.cat(probs)
    all_targets = torch.cat(targets)
    return compute_metrics(
        all_probs,
        all_targets,
        threshold=args.threshold,
        uncertainty_handling=args.uncertainty_handling,
    )


def _apply_deprecated_uncertainty_mode(args: argparse.Namespace) -> None:
    if args.uncertainty_mode is None:
        return
    args.uncertain_label = args.uncertainty_mode
    args.missing_label = "zero"


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved models.")
    parser.add_argument("target", choices=["cbm", "concept", "label"], help="Model type to evaluate.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Checkpoint path.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout for rebuilding the model.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--activation", choices=["none", "relu", "tanh"], default="none")

    # CBM-specific
    parser.add_argument("--predictions", type=Path, help="JSONL of concept predictions (CBM).")
    parser.add_argument("--labels-csv", type=Path, help="CSV with study labels (CBM).")
    parser.add_argument("--study-id-column", default="study_id", help="Column name for study identifiers.")
    parser.add_argument("--label-columns", nargs="+", default=None, help="Label columns to use.")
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
    parser.add_argument("--concept-index", type=Path, help="Concept index JSON when predictions are study_concepts JSONL.")
    parser.add_argument(
        "--study-id-strip-prefix",
        type=str,
        default=None,
        help="If set, strip this prefix from prediction study_id values (e.g., mimic_cxr:study).",
    )
    parser.add_argument(
        "--normalize-ids",
        action="store_true",
        help="Normalize study IDs before aligning predictions/labels (e.g., strip 'study' prefix and leading zeros).",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=None,
        help="Optional split CSV (e.g., mimic-cxr-2.0.0-split.csv.gz) to filter to a split before evaluation.",
    )
    parser.add_argument("--split-column", default="split", help="Split column name in --split-csv.")
    parser.add_argument("--split-target", default="test", help="Split tag to keep (e.g., test/val/train).")

    # Classifier-specific
    parser.add_argument("--features", type=Path, help="Feature tensor (.pt/.npz).")
    parser.add_argument("--labels", type=Path, help="Label tensor (.pt/.npz).")
    parser.add_argument("--mode", choices=["concept", "label"], default="concept")

    parsed = parser.parse_args(argv)
    _apply_deprecated_uncertainty_mode(parsed)

    if parsed.target == "cbm":
        if not parsed.predictions or not parsed.labels_csv or not parsed.label_columns:
            raise SystemExit("CBM eval requires --predictions, --labels-csv, and --label-columns.")
        metrics = _eval_cbm(parsed)
        out_path = Path(parsed.checkpoint).with_suffix(".cbm_eval.json")
    else:
        if not parsed.features or not parsed.labels:
            raise SystemExit("Classifier eval requires --features and --labels.")
        metrics = _eval_classifier(parsed)
        suffix = ".concept_eval.json" if parsed.target == "concept" else ".label_eval.json"
        out_path = Path(parsed.checkpoint).with_suffix(suffix)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
