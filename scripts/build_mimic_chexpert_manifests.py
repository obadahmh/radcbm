#!/usr/bin/env python3
"""Build MIMIC-CXR JPG manifests with CheXpert labels (optionally frontal-only).

Outputs CSVs that other evaluation scripts in this repo consume:
  - columns: study_id,image_path,<CheXpert-14 label columns>
  - image_path is an absolute path to the JPG (derived from dicom_id/subject_id/study_id)

By default, it writes:
  outputs/derived/manifests/mimic_chexpert_trainval.csv
  outputs/derived/manifests/mimic_chexpert_test.csv

If --frontal-only is set, it additionally writes:
  outputs/derived/manifests/mimic_chexpert_trainval_frontal.csv
  outputs/derived/manifests/mimic_chexpert_test_frontal.csv

Frontal filtering uses the MIMIC metadata ViewPosition column (keeps AP/PA).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CHEXPERT_14: List[str] = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Lesion",
    "Lung Opacity",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]


def _derive_mimic_jpg_path(files_root: Path, subject_id: int, study_id: int, dicom_id: str) -> str:
    subj = str(int(subject_id)).zfill(8)
    study = str(int(study_id)).zfill(8)
    dicom = str(dicom_id).strip()
    rel = Path(f"p{subj[:2]}") / f"p{subj}" / f"s{study}" / f"{dicom}.jpg"
    return str((files_root / rel).resolve())


def _normalize_split(val: str) -> str:
    return str(val).strip().lower()


def _is_trainval(split_value: str) -> bool:
    return _normalize_split(split_value) in {"train", "validate", "val", "validation", "valid"}


def _is_test(split_value: str) -> bool:
    return _normalize_split(split_value) in {"test"}


def _is_frontal(view_position: str, allowed: Iterable[str]) -> bool:
    v = str(view_position).strip().upper()
    return v in {a.strip().upper() for a in allowed}


def build_manifest(
    *,
    files_root: Path,
    chexpert_csv: Path,
    split_csv: Path,
    metadata_csv: Path,
    keep_splits: Sequence[str],
    require_viewposition: bool,
    viewpositions: Sequence[str],
) -> pd.DataFrame:
    split = pd.read_csv(split_csv)
    meta = pd.read_csv(metadata_csv)
    chex = pd.read_csv(chexpert_csv)

    # merge to get dicom_id + (subject_id,study_id) + split + ViewPosition
    if "dicom_id" not in split.columns:
        raise SystemExit(f"split CSV missing dicom_id: {split_csv}")
    if not {"dicom_id", "subject_id", "study_id"}.issubset(meta.columns):
        raise SystemExit(f"metadata CSV missing required columns: {metadata_csv}")
    split_meta = split.merge(meta[["dicom_id", "subject_id", "study_id", "ViewPosition"]], on=["dicom_id", "study_id", "subject_id"], how="left")
    df = split_meta.merge(chex, on=["subject_id", "study_id"], how="left")

    df["split_norm"] = df["split"].map(_normalize_split)
    keep = {s.strip().lower() for s in keep_splits}
    df = df[df["split_norm"].isin(keep)].copy()

    # derive image_path
    df["image_path"] = df.apply(
        lambda r: _derive_mimic_jpg_path(files_root, r["subject_id"], r["study_id"], r["dicom_id"]),
        axis=1,
    )

    # Optionally filter to frontal views.
    if require_viewposition:
        df = df[df["ViewPosition"].notna()].copy()
        df = df[df["ViewPosition"].map(lambda v: _is_frontal(v, viewpositions))].copy()

    # Select and order output columns.
    out_cols = ["study_id", "image_path", *CHEXPERT_14]
    missing = [c for c in out_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns after merge: {missing}")
    return df[out_cols]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    from lib.constants import DERIVED_ROOT, MIMIC_CHEXP_CSV, MIMIC_JPG_META_CSV, MIMIC_JPG_ROOT, MIMIC_JPG_SPLIT_CSV

    parser = argparse.ArgumentParser(description="Build MIMIC CheXpert-label manifests (optionally frontal-only).")
    parser.add_argument("--files-root", type=Path, default=MIMIC_JPG_ROOT, help="MIMIC-CXR-JPG files/ root.")
    parser.add_argument("--chexpert-csv", type=Path, default=MIMIC_CHEXP_CSV, help="mimic-cxr-2.0.0-chexpert.csv(.gz).")
    parser.add_argument("--split-csv", type=Path, default=MIMIC_JPG_SPLIT_CSV, help="mimic-cxr-2.0.0-split.csv(.gz).")
    parser.add_argument("--metadata-csv", type=Path, default=MIMIC_JPG_META_CSV, help="mimic-cxr-2.0.0-metadata.csv(.gz).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DERIVED_ROOT / "manifests",
        help="Directory to write output CSVs.",
    )
    parser.add_argument(
        "--frontal-only",
        action="store_true",
        help="Also emit frontal-only manifests by filtering ViewPosition to AP/PA.",
    )
    parser.add_argument(
        "--viewpositions",
        nargs="+",
        default=["AP", "PA"],
        help="Allowed ViewPosition values for frontal-only filtering (default: AP PA).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.expanduser().mkdir(parents=True, exist_ok=True)

    trainval = build_manifest(
        files_root=args.files_root.expanduser(),
        chexpert_csv=args.chexpert_csv.expanduser(),
        split_csv=args.split_csv.expanduser(),
        metadata_csv=args.metadata_csv.expanduser(),
        keep_splits=["train", "validate"],
        require_viewposition=False,
        viewpositions=args.viewpositions,
    )
    test = build_manifest(
        files_root=args.files_root.expanduser(),
        chexpert_csv=args.chexpert_csv.expanduser(),
        split_csv=args.split_csv.expanduser(),
        metadata_csv=args.metadata_csv.expanduser(),
        keep_splits=["test"],
        require_viewposition=False,
        viewpositions=args.viewpositions,
    )

    out_trainval = args.output_dir / "mimic_chexpert_trainval.csv"
    out_test = args.output_dir / "mimic_chexpert_test.csv"
    trainval.to_csv(out_trainval, index=False)
    test.to_csv(out_test, index=False)
    print(f"[done] wrote {out_trainval} ({len(trainval)} rows)")
    print(f"[done] wrote {out_test} ({len(test)} rows)")

    if args.frontal_only:
        trainval_f = build_manifest(
            files_root=args.files_root.expanduser(),
            chexpert_csv=args.chexpert_csv.expanduser(),
            split_csv=args.split_csv.expanduser(),
            metadata_csv=args.metadata_csv.expanduser(),
            keep_splits=["train", "validate"],
            require_viewposition=True,
            viewpositions=args.viewpositions,
        )
        test_f = build_manifest(
            files_root=args.files_root.expanduser(),
            chexpert_csv=args.chexpert_csv.expanduser(),
            split_csv=args.split_csv.expanduser(),
            metadata_csv=args.metadata_csv.expanduser(),
            keep_splits=["test"],
            require_viewposition=True,
            viewpositions=args.viewpositions,
        )
        out_trainval_f = args.output_dir / "mimic_chexpert_trainval_frontal.csv"
        out_test_f = args.output_dir / "mimic_chexpert_test_frontal.csv"
        trainval_f.to_csv(out_trainval_f, index=False)
        test_f.to_csv(out_test_f, index=False)
        print(f"[done] wrote {out_trainval_f} ({len(trainval_f)} rows)")
        print(f"[done] wrote {out_test_f} ({len(test_f)} rows)")


if __name__ == "__main__":
    main()
