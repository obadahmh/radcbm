#!/usr/bin/env python3
"""Convenience script to run the full RadCBM pipeline.

Steps:
 1) Ensure pruned concept bank label matrix exists (labels.npz).
 2) Ensure an images manifest CSV exists (study_id,image_path).
 3) Train an image->concept predictor (MedCLIP or ResNet backbone) and emit predictions JSONL.
 4) Train the gated CBM label head on those predictions.

This script orchestrates existing modules; it does not bundle dataset assets.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.constants import OUTPUTS_ROOT
from concept_extraction import concept_bank_pruning as pruning  # noqa: E402
from concept_extraction.per_study import iter_image_records  # noqa: E402
from training import train_cbm, train_concept_predictor  # noqa: E402


DEFAULT_BANK = OUTPUTS_ROOT / "snomed_mimic_bank_pruned"


def _pick_region_map(bank_dir: Path) -> Optional[Path]:
    for name in ("region_map_refined.json", "region_map.json"):
        candidate = bank_dir / name
        if candidate.exists():
            return candidate
    return None


def ensure_label_matrix(bank_dir: Path) -> Path:
    labels_npz = bank_dir / "labels.npz"
    if labels_npz.exists():
        try:
            import numpy as np  # type: ignore

            data = np.load(labels_npz, allow_pickle=True)
            mode_raw = data["label_mode"] if "label_mode" in data else "binary"
            mode = str(mode_raw.tolist()) if hasattr(mode_raw, "tolist") else str(mode_raw)
            if mode == "multi_assertion":
                return labels_npz
            print(f"[info] existing labels.npz label_mode={mode}; regenerating as multi_assertion for mention-masked supervision")
        except Exception:
            print("[info] existing labels.npz missing metadata; regenerating as multi_assertion for mention-masked supervision")

    inventory = bank_dir / "concept_inventory.pruned.json"
    study_concepts = bank_dir / "study_concepts.pruned.jsonl"
    meta = bank_dir / "concept_bank.pruned.meta.json"
    if not inventory.exists() or not study_concepts.exists():
        raise SystemExit(f"Missing pruned bank artifacts in {bank_dir}; run concept pruning first.")
    argv = [
        "--inventory-path",
        str(inventory),
        "--study-concepts-path",
        str(study_concepts),
        "--output-dir",
        str(bank_dir),
        "--meta-path",
        str(meta),
        "--emit-label-matrix",
        "--label-mode",
        "multi_assertion",
    ]
    print(f"[info] generating label matrix via concept_bank_pruning into {bank_dir}")
    pruning.main(argv)
    if not labels_npz.exists():
        raise SystemExit("Failed to generate labels.npz; check concept_bank_pruning output.")
    return labels_npz


def ensure_images_manifest(dataset: str, out_csv: Path) -> Path:
    if out_csv.exists():
        return out_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    print(f"[info] building image manifest for dataset={dataset} -> {out_csv}")
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        handle.write("study_id,image_path\n")
        count = 0
        for sid, img_path in iter_image_records(dataset):
            handle.write(f"{sid},{img_path}\n")
            count += 1
    if count == 0:
        raise SystemExit(f"No images found for dataset={dataset}; verify dataset paths in lib/constants.py.")
    print(f"[info] wrote {count} image rows to {out_csv}")
    return out_csv


def ensure_pipeline_images_manifest(
    *,
    dataset: str,
    source_csv: Path,
    output_root: Path,
    study_id_prefix: Optional[str],
) -> Path:
    """Ensure output_root/images_manifest.csv exists for downstream figure scripts.

    The RadCBM concept banks use prefixed study IDs (e.g. "mimic_cxr:study123"),
    while many label manifests use bare numeric IDs. For qualitative figures we need
    a manifest keyed by the same IDs used in concept_predictions.jsonl.
    """
    import csv

    out_csv = output_root / "images_manifest.csv"
    if out_csv.exists():
        return out_csv

    if not source_csv.exists():
        raise SystemExit(f"Images CSV not found: {source_csv}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with source_csv.open("r", encoding="utf-8", newline="") as handle_in, out_csv.open(
        "w", encoding="utf-8", newline=""
    ) as handle_out:
        reader = csv.DictReader(handle_in)
        if not reader.fieldnames:
            raise SystemExit(f"Images CSV missing header: {source_csv}")
        if "study_id" not in reader.fieldnames:
            raise SystemExit(f"Images CSV missing 'study_id' column: {source_csv}")
        if "image_path" not in reader.fieldnames:
            raise SystemExit(f"Images CSV missing 'image_path' column: {source_csv}")

        writer = csv.writer(handle_out)
        writer.writerow(["study_id", "image_path"])
        rows = 0
        for row in reader:
            sid = (row.get("study_id") or "").strip()
            img = (row.get("image_path") or "").strip()
            if not sid or not img:
                continue
            if study_id_prefix and not sid.startswith(study_id_prefix):
                sid = f"{study_id_prefix}{sid}"
            writer.writerow([sid, img])
            rows += 1

    if rows == 0:
        raise SystemExit(f"No rows written to {out_csv}; check {source_csv}")
    print(f"[info] wrote {rows} image rows to {out_csv} (dataset={dataset})")
    return out_csv


def run_concept_stage(
    args: argparse.Namespace,
    labels_npz: Path,
    images_csv: Path,
    region_map: Optional[Path],
    output_root: Path,
) -> Path:
    concept_out = output_root / "concept_predictor"
    concept_out.mkdir(parents=True, exist_ok=True)
    predictions_path = args.concept_predictions or (concept_out / "concept_predictions.jsonl")
    if args.concept_predictions and predictions_path.exists():
        print(f"[info] using existing concept predictions: {predictions_path}")
        return predictions_path

    # Backwards-compatible defaults for callers that construct `args` manually
    # (e.g. unit tests or downstream scripts importing run_concept_stage).
    unlabeled_loss = getattr(args, "unlabeled_loss", "none")
    unlabeled_weight = float(getattr(args, "unlabeled_weight", 0.0) or 0.0)
    unlabeled_prior = getattr(args, "unlabeled_prior", None)
    unlabeled_sparsity_threshold = float(getattr(args, "unlabeled_sparsity_threshold", 0.5) or 0.5)

    cp_argv: List[str] = [
        "--images-csv",
        str(images_csv),
        "--labels-npz",
        str(labels_npz),
        "--backbone",
        args.backbone,
        "--image-size",
        str(args.image_size),
        "--batch-size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--threshold",
        str(args.threshold),
        "--concept-unmentioned",
        args.concept_unmentioned,
        "--concept-uncertain",
        args.concept_uncertain,
        "--concept-uncertain-weight",
        str(args.concept_uncertain_weight),
        "--unlabeled-loss",
        unlabeled_loss,
        "--unlabeled-weight",
        str(unlabeled_weight),
        "--unlabeled-sparsity-threshold",
        str(unlabeled_sparsity_threshold),
        "--graph-reg-weight",
        str(args.graph_reg_weight),
        "--graph-reg-source",
        args.graph_reg_source,
        "--dropout",
        str(args.dropout),
        "--output-dir",
        str(concept_out),
        "--emit-predictions",
        str(predictions_path),
    ]
    if args.image_features:
        cp_argv.extend(["--image-features", str(args.image_features)])
    if args.graph_reg_edges:
        cp_argv.extend(["--graph-reg-edges", str(args.graph_reg_edges)])
    if unlabeled_prior is not None:
        cp_argv.extend(["--unlabeled-prior", str(unlabeled_prior)])
    if args.freeze_backbone:
        cp_argv.append("--freeze-backbone")
    if region_map:
        cp_argv.extend(["--region-map", str(region_map), "--region-loss-weight", str(args.region_loss_weight)])
        if args.no_clamp_gates:
            cp_argv.append("--no-clamp-gates")
        cp_argv.extend(["--gate-floor", str(args.gate_floor), "--gate-temperature", str(args.gate_temperature)])
    if args.study_id_strip_prefix:
        cp_argv.extend(["--study-id-strip-prefix", args.study_id_strip_prefix])
    cp_argv.extend(
        [
            "--split-csv",
            str(args.split_csv),
            "--split-column",
            args.split_column,
            "--split-target",
            args.concept_split_target,
        ]
    )
    print(f"[info] training concept predictor -> {concept_out}")
    train_concept_predictor.main(cp_argv)
    if not predictions_path.exists():
        raise SystemExit(f"Concept predictions missing: {predictions_path}")
    return predictions_path


def run_cbm_stage(
    args: argparse.Namespace,
    predictions_path: Path,
    region_map: Optional[Path],
    output_root: Path,
) -> Path:
    cbm_out = output_root / "cbm"
    cbm_out.mkdir(parents=True, exist_ok=True)
    if args.labels_csv is None:
        raise SystemExit("CBM stage requires --labels-csv pointing to label CSV (CheXpert-style).")

    cbm_argv: List[str] = [
        "--predictions",
        str(predictions_path),
        "--labels-csv",
        str(args.labels_csv),
        "--study-id-column",
        args.study_id_column,
        "--epochs",
        str(args.cbm_epochs),
        "--batch-size",
        str(args.cbm_batch_size),
        "--lr",
        str(args.cbm_lr),
        "--dropout",
        str(args.cbm_dropout),
        "--label-l1",
        str(args.cbm_label_l1),
        "--threshold",
        str(args.threshold),
        "--missing-label",
        args.missing_label,
        "--uncertain-label",
        args.uncertain_label,
        "--uncertainty-handling",
        args.uncertainty_handling,
        "--gate-floor",
        str(args.gate_floor),
        "--gate-temperature",
        str(args.gate_temperature),
        "--output-dir",
        str(cbm_out),
    ]
    concept_index_path = args.bank_dir.expanduser() / "concept_index.json"
    if concept_index_path.exists():
        cbm_argv.extend(["--concept-index", str(concept_index_path)])
    if args.study_id_strip_prefix:
        cbm_argv.extend(["--study-id-strip-prefix", args.study_id_strip_prefix])
    if args.label_columns:
        cbm_argv.extend(["--label-columns", *args.label_columns])
    if region_map:
        cbm_argv.extend(["--region-map", str(region_map), "--region-loss-weight", str(args.region_loss_weight)])
        if args.no_clamp_gates:
            cbm_argv.append("--no-clamp-gates")
    cbm_argv.extend(
        [
            "--split-csv",
            str(args.split_csv),
            "--split-column",
            args.split_column,
        ]
    )
    print(f"[info] training gated CBM label head -> {cbm_out}")
    train_cbm.train_main(cbm_argv)
    return cbm_out / "cbm_metrics.json"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RadCBM pipelines and baselines.")
    parser.add_argument("--dataset", choices=["mimic_cxr", "chexpert_plus"], required=True)
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK, help="Pruned concept bank directory.")
    parser.add_argument("--images-csv", type=Path, default=None, help="Optional prebuilt images manifest CSV.")
    parser.add_argument("--labels-npz", type=Path, default=None, help="Optional prebuilt labels.npz from concept pruning.")
    parser.add_argument("--labels-csv", type=Path, required=True, help="Label CSV for CBM (CheXpert-style).")
    parser.add_argument("--label-columns", nargs="+", default=None, help="Label columns for CBM training.")
    parser.add_argument("--study-id-column", default="study_id", help="Study ID column in the label CSV.")
    parser.add_argument(
        "--missing-label",
        choices=["zero", "ignore"],
        default="ignore",
        help="How to treat missing/blank labels in the label CSV (default: ignore -> -1).",
    )
    parser.add_argument(
        "--uncertain-label",
        choices=["zero", "positive", "ignore"],
        default="ignore",
        help="How to treat CheXpert uncertain labels (-1) in the label CSV (default: ignore -> -1).",
    )
    parser.add_argument(
        "--uncertainty-handling",
        choices=["positive", "negative", "ignore"],
        default="ignore",
        help="How to treat -1 targets in metric computation (default: ignore).",
    )
    parser.add_argument(
        "--study-id-strip-prefix",
        type=str,
        default=None,
        help="If set, strip this prefix from image/concept IDs (e.g., 'mimic_cxr:study').",
    )
    parser.add_argument("--concept-predictions", type=Path, default=None, help="Skip concept training and reuse this JSONL.")
    parser.add_argument(
        "--split-csv",
        type=Path,
        required=True,
        help="Split CSV with study_id,split columns. Required; random splitting is disabled.",
    )
    parser.add_argument("--split-column", default="split", help="Split column name when using --split-csv.")
    parser.add_argument(
        "--concept-split-target",
        "--split-target",
        dest="concept_split_target",
        default="train",
        help="Split value to keep for concept training.",
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUTS_ROOT / "radcbm_pipeline")
    # Concept predictor opts
    parser.add_argument("--backbone", choices=["medclip_resnet", "medclip_vit", "resnet18", "resnet50"], default="medclip_resnet")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze backbone for concept predictor.")
    parser.add_argument(
        "--image-features",
        type=Path,
        default=None,
        help="Optional .pt cache of MedCLIP image embeddings for the concept predictor (implies frozen MedCLIP backbone).",
    )
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--region-loss-weight", type=float, default=1.0, help="Region loss weight for concept + CBM heads.")
    parser.add_argument("--no-clamp-gates", action="store_true", help="Disable gate clamping in concept/CBM stages.")
    parser.add_argument("--gate-floor", type=float, default=0.1, help="Floor epsilon for region gates (soft-gating).")
    parser.add_argument("--gate-temperature", type=float, default=1.0, help="Temperature for region logits before sigmoid.")
    parser.add_argument(
        "--concept-unmentioned",
        choices=["ignore", "negative"],
        default="ignore",
        help="How to treat unmentioned concepts in concept supervision (default: ignore).",
    )
    parser.add_argument(
        "--concept-uncertain",
        choices=["ignore", "soft", "negative", "positive"],
        default="ignore",
        help="How to treat uncertain concept mentions in concept supervision (default: ignore).",
    )
    parser.add_argument(
        "--concept-uncertain-weight",
        type=float,
        default=0.5,
        help="Loss weight for uncertain concept mentions when --concept-uncertain soft (default: 0.5).",
    )
    parser.add_argument(
        "--unlabeled-loss",
        choices=["none", "pu", "sparsity"],
        default="none",
        help="Optional unlabeled regularizer: PU risk or sparsity penalty on unmentioned concepts.",
    )
    parser.add_argument(
        "--unlabeled-weight",
        type=float,
        default=0.0,
        help="Weight for the unlabeled regularizer (default: 0.0).",
    )
    parser.add_argument(
        "--unlabeled-prior",
        type=float,
        default=None,
        help="PU class prior (if omitted, estimated from labeled present/absent entries).",
    )
    parser.add_argument(
        "--unlabeled-sparsity-threshold",
        type=float,
        default=0.5,
        help="Threshold for sparsity penalty on unlabeled predictions (default: 0.5).",
    )
    parser.add_argument(
        "--graph-reg-weight",
        type=float,
        default=0.0,
        help="Ontology-aware regularization weight for concept predictor (default: 0.0).",
    )
    parser.add_argument(
        "--graph-reg-source",
        choices=["none", "region_chain"],
        default="none",
        help="How to construct the concept graph for regularization (default: none).",
    )
    parser.add_argument(
        "--graph-reg-edges",
        type=Path,
        default=None,
        help="Optional JSON file with {'edges': [[i,j], ...]} for concept-graph regularization.",
    )
    # CBM opts
    parser.add_argument("--cbm-epochs", type=int, default=25)
    parser.add_argument("--cbm-batch-size", type=int, default=16)
    parser.add_argument("--cbm-lr", type=float, default=1e-4)
    parser.add_argument("--cbm-dropout", type=float, default=0.3)
    parser.add_argument(
        "--cbm-label-l1",
        type=float,
        default=0.0,
        help="Optional L1 penalty (mean |W|) on the bias-free linear label head weights to encourage sparse explanations.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    bank_dir = args.bank_dir.expanduser()
    output_root = args.output_root.expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    if args.study_id_strip_prefix is None and args.dataset == "mimic_cxr":
        # MIMIC concept-bank study IDs are keyed as "mimic_cxr:study{study_id}", while the official split file
        # uses bare numeric study IDs. Default to stripping this prefix so split alignment + CBM label matching work.
        args.study_id_strip_prefix = "mimic_cxr:study"
        print(f"[info] inferred --study-id-strip-prefix={args.study_id_strip_prefix!r} for dataset=mimic_cxr")

    images_csv = args.images_csv.expanduser() if args.images_csv else ensure_images_manifest(
        args.dataset, output_root / "images_manifest.csv"
    )
    # Some downstream scripts expect {pipeline_dir}/images_manifest.csv to exist with prefixed IDs.
    if args.images_csv:
        ensure_pipeline_images_manifest(
            dataset=args.dataset,
            source_csv=images_csv,
            output_root=output_root,
            study_id_prefix=("mimic_cxr:study" if args.dataset == "mimic_cxr" else None),
        )
    region_map = _pick_region_map(bank_dir)
    if region_map is None:
        print(f"[warn] no region map found in {bank_dir}; proceeding without gating.")

    labels_npz = args.labels_npz.expanduser() if args.labels_npz else ensure_label_matrix(bank_dir)
    predictions_path = run_concept_stage(args, labels_npz, images_csv, region_map, output_root)
    cbm_metrics = run_cbm_stage(args, predictions_path, region_map, output_root)

    summary = {
        "labels_npz": str(labels_npz),
        "images_csv": str(images_csv),
        "concept_predictions": str(predictions_path),
        "cbm_metrics": str(cbm_metrics),
        "region_map": str(region_map) if region_map else None,
        "dataset": args.dataset,
    }
    summary_path = output_root / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[done] pipeline summary -> {summary_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
