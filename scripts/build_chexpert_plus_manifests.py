#!/usr/bin/env python3
"""Build CheXpert Plus manifests for evaluation scripts in this repo.

Writes CSVs under outputs/derived/manifests/ with columns:
  study_id,image_path,<CheXpert-14 label columns>

This is analogous to scripts/build_mimic_chexpert_manifests.py, but uses the
CheXpert Plus table CSV and PNG root.

Typical source tables on disk:
  - df_chexpert_plus_240401.csv           (reports + metadata, no labels)
  - df_chexpert_with_labels.csv          (adds CheXpert-14 labeler outputs)

If you want to run baselines (MedCLIP / CXR-CLIP / CheXzero) you almost
certainly want the *with_labels* table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.constants import CHEXPERT_PLUS_CSV, CHEXPERT_PLUS_PATH_COL, CHEXPERT_PLUS_ROOT, DERIVED_ROOT  # noqa: E402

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


def _default_table_csv() -> Path:
    candidate = CHEXPERT_PLUS_CSV.with_name("df_chexpert_with_labels.csv")
    return candidate if candidate.exists() else CHEXPERT_PLUS_CSV


def _auto_choose_path(primary: Path, fallbacks: Sequence[Path], *, what: str) -> Path:
    primary = primary.expanduser()
    if primary.exists():
        return primary
    for fb in fallbacks:
        fb = fb.expanduser()
        if fb.exists():
            print(f"[warn] {what} not found at {primary}; using {fb}")
            return fb
    raise SystemExit(f"{what} not found: {primary} (also tried: {list(map(str, fallbacks))})")


def _resolve_image_path(images_root: Path, rel_path: str) -> Path | None:
    rel = str(rel_path).strip()
    if not rel:
        return None
    path = Path(rel)
    if not path.is_absolute():
        path = images_root / path
    path = path.expanduser()
    if path.exists():
        return path.resolve()

    # Common CheXpert Plus packaging: paths point to .jpg but files are .png.
    stem = path.with_suffix("")
    for ext in (".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG"):
        try:
            cand = stem.with_suffix(ext)
        except ValueError:
            continue
        if cand.exists():
            return cand.resolve()
    return None


def _normalize_split(val: str) -> str:
    return str(val).strip().lower()


def _study_id_from_image_path(image_path: str) -> str | None:
    parts = [p for p in Path(str(image_path)).as_posix().split("/") if p]
    for i in range(len(parts) - 1):
        if parts[i].lower().startswith("patient") and parts[i + 1].lower().startswith("study"):
            return f"chexpert_plus:{parts[i]}/{parts[i + 1]}"
    return None


def _normalize_patient_id(pid: str) -> str:
    pid = str(pid or "").strip()
    if pid.lower().startswith("patient"):
        pid = pid[len("patient") :]
    return pid.strip()


def _study_id_from_row(row: pd.Series) -> str:
    # CheXpert Plus doesn't have a single canonical ID; fall back to a stable synthetic key.
    pid = _normalize_patient_id(row.get("deid_patient_id", ""))
    order = str(row.get("patient_report_date_order", "")).strip()
    if pid and order and order.lower() != "nan":
        return f"chexpert_plus:patient{pid}/study{order}"
    if pid:
        return f"chexpert_plus:patient{pid}"
    return f"chexpert_plus:row{int(row.name)}"


def build_manifest(
    *,
    table_df: pd.DataFrame,
    images_root: Path,
    keep_splits: Sequence[str],
    frontal_only: bool,
    ap_pa: Sequence[str] | None,
    path_col: str,
    assume_ext: str,
    check_exists: bool,
    fill_missing_labels: bool,
) -> pd.DataFrame:
    if not images_root.exists():
        raise SystemExit(f"Missing --images-root: {images_root}")

    df = table_df
    if path_col not in df.columns:
        raise SystemExit(f"Missing image path column '{path_col}' in the loaded table.")
    if "split" not in df.columns:
        raise SystemExit("Missing split column 'split' in the loaded table.")

    if "split_norm" not in df.columns:
        df = df.copy()
        df["split_norm"] = df["split"].map(_normalize_split)
    keep = {s.strip().lower() for s in keep_splits}
    df = df[df["split_norm"].isin(keep)].copy()

    if frontal_only:
        if "frontal_lateral" not in df.columns:
            raise SystemExit("--frontal-only requires a frontal_lateral column in the loaded table.")
        df = df[df["frontal_lateral"].astype(str).str.strip().str.lower() == "frontal"].copy()
        if ap_pa is not None:
            if "ap_pa" not in df.columns:
                raise SystemExit("--ap-pa requires an ap_pa column in the loaded table.")
            allowed = {v.strip().upper() for v in ap_pa}
            df = df[df["ap_pa"].astype(str).str.strip().str.upper().isin(allowed)].copy()

    rel_paths = df[path_col].astype(str).str.strip()
    if assume_ext != "auto":
        ext = "." + assume_ext.lstrip(".")
        rel_paths = rel_paths.map(lambda p: str(Path(p).with_suffix(ext)))
        abs_paths = rel_paths.map(lambda p: str((images_root / p).expanduser()))
        if check_exists:
            resolved = abs_paths.map(lambda p: Path(p).resolve() if Path(p).exists() else None)
        else:
            resolved = abs_paths.map(lambda p: Path(p).resolve(strict=False))
    else:
        if check_exists:
            resolved = rel_paths.map(lambda p: _resolve_image_path(images_root, p))
        else:
            resolved = rel_paths.map(lambda p: (images_root / p).expanduser().resolve(strict=False))

    if check_exists:
        missing = resolved.isna()
        missing_count = int(missing.sum())
        if missing_count:
            print(f"[warn] dropping {missing_count} rows with missing/unresolvable image paths")
            if missing_count / max(len(df), 1) > 0.25:
                raise SystemExit(
                    "Too many missing image paths after resolution. "
                    "Check --images-root and --assume-ext (or use --assume-ext auto)."
                )
            df = df[~missing].copy()
            resolved = resolved[~missing]
    else:
        # Lightweight sanity check to avoid silently writing manifests that point to nowhere.
        sample = resolved.head(64).tolist()
        exist_count = sum(Path(p).exists() for p in sample if p)
        if sample and exist_count == 0:
            raise SystemExit(
                "Resolved image paths do not exist on disk (0/64 sample). "
                "Check --images-root and --assume-ext (try --assume-ext png or --assume-ext auto). "
                "You can also pass --check-exists to validate all rows."
            )
    df["image_path"] = resolved.map(str)

    # Prefer deriving a stable ID from the file path (matches patient*/study* folder structure).
    from_path = df["image_path"].map(_study_id_from_image_path)
    df["study_id"] = from_path
    missing_ids = df["study_id"].isna()
    if bool(missing_ids.any()):
        df.loc[missing_ids, "study_id"] = df.loc[missing_ids].apply(_study_id_from_row, axis=1)

    label_cols = [c for c in CHEXPERT_14 if c in df.columns]
    missing = [c for c in CHEXPERT_14 if c not in df.columns]
    if missing:
        raise SystemExit(
            "Missing CheXpert-14 label columns in the table CSV; "
            f"expected {missing}. Use df_chexpert_with_labels.csv."
        )

    if fill_missing_labels:
        for col in label_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    out_cols = ["study_id", "image_path", *label_cols]
    return df[out_cols]


def _load_table(table_csv: Path, *, path_col: str) -> pd.DataFrame:
    # Read only the columns we need once; we slice per split/view later.
    want = list(
        dict.fromkeys(
            [
                "split",
                path_col,
                "deid_patient_id",
                "patient_report_date_order",
                "frontal_lateral",
                "ap_pa",
                *CHEXPERT_14,
            ]
        )
    )
    try:
        df = pd.read_csv(table_csv, usecols=lambda c: c in set(want))
    except Exception:
        df = pd.read_csv(table_csv)
    return df


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CheXpert Plus label manifests (optionally frontal-only).")
    parser.add_argument(
        "--table-csv",
        type=Path,
        default=_default_table_csv(),
        help="CheXpert Plus table CSV (prefer df_chexpert_with_labels.csv).",
    )
    parser.add_argument("--images-root", type=Path, default=CHEXPERT_PLUS_ROOT, help="CheXpert Plus image root (PNG).")
    parser.add_argument(
        "--path-col",
        type=str,
        default=str(CHEXPERT_PLUS_PATH_COL),
        help="Column containing image paths (default from cfg).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DERIVED_ROOT / "manifests",
        help="Directory to write output CSVs.",
    )
    parser.add_argument(
        "--frontal-only",
        action="store_true",
        help="Emit additional *_frontal.csv manifests filtered to frontal images (and optional AP/PA).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid"],
        help="Which splits to write manifests for (any of: train valid). Default: train valid.",
    )
    parser.add_argument(
        "--assume-ext",
        choices=["auto", "png", "jpg"],
        default="png",
        help="Fast path resolution: rewrite all image paths to this extension before joining with --images-root.",
    )
    parser.add_argument(
        "--check-exists",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Check filesystem existence and drop rows that cannot be resolved (slower). (default: False)",
    )
    parser.add_argument(
        "--fill-missing-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fill blank/NaN CheXpert label cells with 0.0 (default: enabled).",
    )
    parser.add_argument(
        "--ap-pa",
        nargs="+",
        default=["AP", "PA"],
        help="Allowed ap_pa values when using --frontal-only (default: AP PA).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.expanduser().mkdir(parents=True, exist_ok=True)

    # Prefer common external-drive locations if cfg points elsewhere.
    args.table_csv = _auto_choose_path(
        args.table_csv,
        [
            Path("/mnt/e/CheXpert/df_chexpert_with_labels.csv"),
            Path("/mnt/e/CheXpert/df_chexpert_plus_240401.csv"),
        ],
        what="CheXpert Plus table CSV",
    )
    args.images_root = _auto_choose_path(
        args.images_root,
        [Path("/mnt/e/CheXpert/PNG")],
        what="CheXpert Plus images root",
    )

    table_df = _load_table(args.table_csv, path_col=args.path_col)
    if args.path_col not in table_df.columns:
        raise SystemExit(f"Missing image path column '{args.path_col}' in {args.table_csv}")
    if "split" not in table_df.columns:
        raise SystemExit(f"Missing split column 'split' in {args.table_csv}")

    # Cache normalized splits once.
    table_df = table_df.copy()
    table_df["split_norm"] = table_df["split"].map(_normalize_split)

    splits_norm = {s.strip().lower() for s in (args.splits or [])}
    wants_train = "train" in splits_norm
    wants_valid = "valid" in splits_norm or "val" in splits_norm

    if wants_train:
        train = build_manifest(
            table_df=table_df,
            images_root=args.images_root.expanduser(),
            keep_splits=["train"],
            frontal_only=False,
            ap_pa=None,
            path_col=args.path_col,
            assume_ext=args.assume_ext,
            check_exists=bool(args.check_exists),
            fill_missing_labels=bool(args.fill_missing_labels),
        )
        out_train = args.output_dir / "chexpert_plus_train.csv"
        train.to_csv(out_train, index=False)
        print(f"[done] wrote {out_train} ({len(train)} rows)")

    if wants_valid:
        valid = build_manifest(
            table_df=table_df,
            images_root=args.images_root.expanduser(),
            keep_splits=["valid", "val", "validate", "validation"],
            frontal_only=False,
            ap_pa=None,
            path_col=args.path_col,
            assume_ext=args.assume_ext,
            check_exists=bool(args.check_exists),
            fill_missing_labels=bool(args.fill_missing_labels),
        )
        out_valid = args.output_dir / "chexpert_plus_valid.csv"
        valid.to_csv(out_valid, index=False)
        print(f"[done] wrote {out_valid} ({len(valid)} rows)")

    if args.frontal_only:
        if wants_train:
            train_f = build_manifest(
                table_df=table_df,
                images_root=args.images_root.expanduser(),
                keep_splits=["train"],
                frontal_only=True,
                ap_pa=args.ap_pa,
                path_col=args.path_col,
                assume_ext=args.assume_ext,
                check_exists=bool(args.check_exists),
                fill_missing_labels=bool(args.fill_missing_labels),
            )
            out_train_f = args.output_dir / "chexpert_plus_train_frontal.csv"
            train_f.to_csv(out_train_f, index=False)
            print(f"[done] wrote {out_train_f} ({len(train_f)} rows)")

        if wants_valid:
            valid_f = build_manifest(
                table_df=table_df,
                images_root=args.images_root.expanduser(),
                keep_splits=["valid", "val", "validate", "validation"],
                frontal_only=True,
                ap_pa=args.ap_pa,
                path_col=args.path_col,
                assume_ext=args.assume_ext,
                check_exists=bool(args.check_exists),
                fill_missing_labels=bool(args.fill_missing_labels),
            )
            out_valid_f = args.output_dir / "chexpert_plus_valid_frontal.csv"
            valid_f.to_csv(out_valid_f, index=False)
            print(f"[done] wrote {out_valid_f} ({len(valid_f)} rows)")


if __name__ == "__main__":
    main()
