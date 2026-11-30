#!/usr/bin/env python3
"""Generate MedCLIP image embedding caches from manifest CSVs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.embedding_cache import (  # noqa: E402
    load_manifest,
    load_medclip_for_embeddings,
    load_or_compute_image_embeddings,
)
from lib.constants import EMBEDDINGS_CACHE_ROOT  # noqa: E402

try:  # optional dependency metadata
    from medclip import constants as medclip_constants  # type: ignore
except Exception:  # pragma: no cover
    medclip_constants = None  # type: ignore


def _hash_manifest(study_ids: Sequence[str], image_paths: Sequence[Path]) -> str:
    hasher = hashlib.sha1()
    for sid, path in zip(study_ids, image_paths):
        hasher.update(str(sid).encode("utf-8", errors="ignore"))
        hasher.update(b"\t")
        hasher.update(str(path).encode("utf-8", errors="ignore"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _processor_recipe(processor: Any) -> Dict[str, Any]:
    feat = getattr(processor, "feature_extractor", None)
    if feat is None:
        return {}
    def _as_list(value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        if hasattr(value, "tolist"):
            try:
                converted = value.tolist()
                return converted if isinstance(converted, list) else [converted]
            except Exception:
                pass
        return [value]

    return {
        "feature_extractor": type(feat).__name__,
        "do_resize": bool(getattr(feat, "do_resize", False)),
        "size": int(getattr(feat, "size", 0) or 0),
        "resample": int(getattr(feat, "resample", 0) or 0),
        "do_center_crop": bool(getattr(feat, "do_center_crop", False)),
        "crop_size": int(getattr(feat, "crop_size", 0) or 0),
        "do_normalize": bool(getattr(feat, "do_normalize", False)),
        "image_mean": _as_list(getattr(feat, "image_mean", None)),
        "image_std": _as_list(getattr(feat, "image_std", None)),
        "do_convert_rgb": bool(getattr(feat, "do_convert_rgb", False)),
        "do_pad_square": bool(getattr(feat, "do_pad_square", False)),
    }


def _default_backbone_name(variant: str) -> str | None:
    if medclip_constants is None:
        return None
    if variant.lower() == "vit":
        return str(getattr(medclip_constants, "VIT_TYPE", ""))
    return None


def _write_meta(path: Path, payload: Dict[str, Any]) -> None:
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache MedCLIP image embeddings for manifest CSVs.")
    parser.add_argument("--manifests", nargs="+", type=Path, required=True, help="Manifest CSV(s).")
    parser.add_argument("--variant", choices=["resnet", "vit"], default="vit")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, default=EMBEDDINGS_CACHE_ROOT)
    parser.add_argument(
        "--dedup-study-ids",
        dest="dedup_study_ids",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Deduplicate by study_id (default: false; one example = one image).",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_medclip_for_embeddings(device=device, variant=args.variant)

    cache_dir = args.cache_dir.expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    for manifest_path in args.manifests:
        manifest_path = manifest_path.expanduser()
        manifest = load_manifest(
            manifest_path,
            label_columns=[],
            missing_mode="ignore",
            uncertain_mode="ignore",
            require_paths_exist=True,
            dedup_study_ids=bool(args.dedup_study_ids),
        )
        stem = f"{manifest_path.stem}_{args.variant}_emb"
        if args.dedup_study_ids:
            stem = f"{stem}_dedup1"
        cache_path = cache_dir / f"{stem}.pt"

        embs = load_or_compute_image_embeddings(
            processor,
            model,
            manifest.image_paths,
            batch_size=int(args.batch_size),
            device=device,
            cache_path=cache_path,
            resume=bool(args.resume),
        )

        meta = {
            "cache_path": str(cache_path),
            "manifest_path": str(manifest_path),
            "manifest_hash": _hash_manifest(manifest.study_ids, manifest.image_paths),
            "num_rows": int(len(manifest.study_ids)),
            "embedding_dim": int(embs.shape[1]),
            "dedup_study_ids": bool(args.dedup_study_ids),
            "variant": str(args.variant),
            "vision_backbone": _default_backbone_name(str(args.variant)),
            "preprocess": _processor_recipe(processor),
        }
        _write_meta(cache_path, meta)
        print(f"[done] {manifest_path} -> {cache_path} ({embs.shape[0]}x{embs.shape[1]})")


if __name__ == "__main__":
    main()
