#!/usr/bin/env python3
"""Train an image -> concept predictor with optional hierarchical regions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.constants import OUTPUTS_ROOT
from lib.data import set_seed
from lib.cbm import (
    HierarchicalCBMHead,
    build_region_targets,
    compute_auc_scores,
    compute_plausibility,
    load_region_map,
    masked_bce_with_logits,
    normality_concept_mask,
    unlabeled_pu_loss,
    unlabeled_sparsity_loss,
)
from lib.metrics import compute_metrics
from lib.splits import load_split_ids

try:  # optional progress bars
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None


def _forward_with_optional_gates(
    model: nn.Module, imgs: torch.Tensor, region_targets: Optional[torch.Tensor], clamp_gates: bool
) -> torch.Tensor:
    """Call model, passing gate args when supported."""
    if clamp_gates and region_targets is not None:
        # HierarchicalCBMHead clamps via multiplication; treat unknown (-1) as neutral (1.0).
        region_targets = torch.where(region_targets == -1, torch.ones_like(region_targets), region_targets)
    try:
        return model(imgs, region_targets=region_targets, clamp_regions=clamp_gates)
    except TypeError:
        return model(imgs)


def _progress_enabled() -> bool:
    flag = os.environ.get("SHOW_PROGRESS", "").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    return bool(getattr(sys.stderr, "isatty", lambda: False)())


@dataclass
class ImageExample:
    study_id: str
    path: Path
    concept: torch.Tensor  # shape [num_concepts]
    region: Optional[torch.Tensor] = None


class ConceptImageDataset(Dataset):
    def __init__(self, examples: List[ImageExample], transform):
        self.examples = examples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        ex = self.examples[idx]
        with Image.open(ex.path) as img:
            img = img.convert("RGB")
            tensor = self.transform(img)
        if ex.region is not None:
            return tensor, ex.concept, ex.region, ex.study_id
        return tensor, ex.concept, None, ex.study_id


class ConceptFeatureDataset(Dataset):
    def __init__(
        self,
        features: torch.Tensor,
        targets: torch.Tensor,
        study_ids: Sequence[str],
        region_targets: Optional[torch.Tensor] = None,
    ):
        self.features = features
        self.targets = targets
        self.study_ids = list(study_ids)
        self.region_targets = region_targets

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        if self.region_targets is not None:
            return self.features[idx], self.targets[idx], self.region_targets[idx], self.study_ids[idx]
        return self.features[idx], self.targets[idx], None, self.study_ids[idx]


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train image->concept predictor.")
    parser.add_argument("--images-csv", required=True, type=Path, help="CSV with study_id,image_path columns.")
    parser.add_argument("--labels-npz", required=True, type=Path, help="NPZ with labels and study_ids arrays.")
    parser.add_argument("--images-root", type=Path, default=None, help="Optional root to prepend to relative image paths.")
    parser.add_argument(
        "--image-features",
        type=Path,
        default=None,
        help="Optional .pt cache of MedCLIP image embeddings (vision output) keyed by study_id.",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        required=True,
        help="Split CSV with study_id,split columns. Required; random splitting is disabled.",
    )
    parser.add_argument("--split-column", default="split", help="Split column name in --split-csv.")
    parser.add_argument("--split-target", default="train", help="Split value to use for training.")
    parser.add_argument("--val-split-target", default="val", help="Split value to use for validation (default: val/validate).")
    parser.add_argument(
        "--study-id-strip-prefix",
        type=str,
        default=None,
        help="Optional prefix to strip from study_id values when matching against --split-csv.",
    )
    parser.add_argument("--backbone", choices=["resnet18", "resnet50", "medclip_resnet", "medclip_vit"], default="resnet18")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze backbone parameters.")
    parser.add_argument(
        "--medclip-processor",
        action="store_true",
        help="Use MedCLIPProcessor defaults for image preprocessing when using MedCLIP backbones.",
    )
    parser.add_argument(
        "--concept-unmentioned",
        choices=["ignore", "negative"],
        default="ignore",
        help="How to treat unmentioned concepts when labels are multi-assertion (default: ignore -> -1 mask).",
    )
    parser.add_argument(
        "--concept-uncertain",
        choices=["ignore", "soft", "negative", "positive"],
        default="ignore",
        help="How to treat 'uncertain' assertions when labels are multi-assertion (default: ignore).",
    )
    parser.add_argument(
        "--concept-uncertain-weight",
        type=float,
        default=0.5,
        help="Loss weight for uncertain assertions when --concept-uncertain soft (default: 0.5).",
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
    parser.add_argument("--gate-floor", type=float, default=0.1, help="Floor epsilon for region gates (soft-gating).")
    parser.add_argument("--gate-temperature", type=float, default=1.0, help="Temperature for region logits before sigmoid.")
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
    parser.add_argument(
        "--region-map",
        type=Path,
        default=None,
        help="Optional concept->region map JSON for hierarchical gating head.",
    )
    parser.add_argument(
        "--region-loss-weight",
        type=float,
        default=1.0,
        help="Weight for optional region supervision when --region-map is provided (set 0 to disable).",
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
    parser.add_argument(
        "--emit-predictions",
        type=Path,
        default=None,
        help="Optional path to write study-level concept predictions JSONL (train+val).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_ROOT / "concept_predictor")
    return parser.parse_args(argv)


def _load_labels_npz(path: Path) -> Tuple[np.ndarray, List[str], Optional[List[str]], Dict[str, object]]:
    data = np.load(path, allow_pickle=True)
    labels = data["labels"]
    study_ids = data["study_ids"]
    study_ids = [str(sid) for sid in study_ids.tolist()]
    concept_names: Optional[List[str]] = None
    if "concept_names" in data:
        names_raw = data["concept_names"]
        names_list = names_raw.tolist() if hasattr(names_raw, "tolist") else list(names_raw)
        concept_names = [str(name) for name in names_list]
    meta: Dict[str, object] = {}
    if "label_mode" in data:
        mode_raw = data["label_mode"]
        mode = str(mode_raw.tolist()) if hasattr(mode_raw, "tolist") else str(mode_raw)
        meta["label_mode"] = mode
    if "assertion_codes" in data:
        codes_raw = data["assertion_codes"]
        codes_list = codes_raw.tolist() if hasattr(codes_raw, "tolist") else list(codes_raw)
        meta["assertion_codes"] = [str(val) for val in codes_list]
    return labels, study_ids, concept_names, meta


def _convert_assertion_labels(
    labels_arr: np.ndarray,
    meta: Dict[str, object],
    *,
    unmentioned: str,
    uncertain: str,
) -> np.ndarray:
    """Convert a multi-assertion label matrix into float targets with -1 masking.

    Expected encoding (concept_bank_pruning.py --label-mode multi_assertion):
      0=none (unmentioned), 1=absent, 2=uncertain, 3=present
    Output encoding:
      -1=ignore, 0=negative, 1=positive, 0.5=soft uncertain (optional)
    """
    label_mode = str(meta.get("label_mode") or "")
    if label_mode != "multi_assertion":
        return labels_arr.astype(np.float32)

    codes = labels_arr.astype(np.int64, copy=False)
    if not np.isin(codes, [0, 1, 2, 3]).all():
        bad = np.unique(codes[~np.isin(codes, [0, 1, 2, 3])])
        raise RuntimeError(f"Unexpected assertion codes in labels.npz: {bad.tolist()}")

    out = np.full(codes.shape, fill_value=-1.0, dtype=np.float32)
    if unmentioned == "negative":
        out[codes == 0] = 0.0
    out[codes == 1] = 0.0
    if uncertain == "ignore":
        out[codes == 2] = -1.0
    elif uncertain == "soft":
        out[codes == 2] = 0.5
    elif uncertain == "negative":
        out[codes == 2] = 0.0
    elif uncertain == "positive":
        out[codes == 2] = 1.0
    else:
        raise ValueError("uncertain must be one of {'ignore','soft','negative','positive'}")
    out[codes == 3] = 1.0
    return out


def _targets_for_metrics(targets: torch.Tensor) -> torch.Tensor:
    """Prepare targets for compute_metrics: ignore masked (-1) and soft (0.5) entries."""
    t = targets.clone()
    # For concept supervision, we treat 0.5 as "uncertain" and ignore it for metrics by default.
    t = torch.where(t == 0.5, torch.tensor(-1.0, device=t.device, dtype=t.dtype), t)
    return t


def _load_graph_edges(path: Path) -> torch.Tensor:
    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    edges = payload.get("edges") if isinstance(payload, dict) else payload
    if not isinstance(edges, list) or not edges:
        raise RuntimeError("Graph edges JSON must be a list or {'edges': [...]} with at least one edge.")
    pairs = []
    for item in edges:
        if not (isinstance(item, (list, tuple)) and len(item) == 2):
            continue
        a, b = int(item[0]), int(item[1])
        if a == b:
            continue
        pairs.append((a, b))
    if not pairs:
        raise RuntimeError("No valid edges found in graph JSON.")
    return torch.tensor(pairs, dtype=torch.long)


def _region_chain_edges(concept_to_region: Sequence[int]) -> torch.Tensor:
    buckets: Dict[int, List[int]] = {}
    for idx, ridx in enumerate(concept_to_region):
        if int(ridx) < 0:
            continue
        buckets.setdefault(int(ridx), []).append(int(idx))
    pairs = []
    for indices in buckets.values():
        indices = sorted(indices)
        for a, b in zip(indices, indices[1:]):
            pairs.append((a, b))
    if not pairs:
        return torch.zeros((0, 2), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long)


def _get_concept_weight_matrix(model: nn.Module) -> Optional[torch.Tensor]:
    if hasattr(model, "head"):
        head = getattr(model, "head")
        if hasattr(head, "label_head"):
            label_head = getattr(head, "label_head")
            if hasattr(label_head, "weight"):
                return label_head.weight
        if isinstance(head, nn.Sequential) and len(head) >= 1 and isinstance(head[-1], nn.Linear):
            return head[-1].weight
    if hasattr(model, "feature_head"):
        feature_head = getattr(model, "feature_head")
        if isinstance(feature_head, nn.Sequential) and len(feature_head) >= 1 and isinstance(feature_head[-1], nn.Linear):
            return feature_head[-1].weight
    if isinstance(model, nn.Sequential) and len(model) >= 1:
        last = model[-1]
        if isinstance(last, nn.Sequential) and len(last) >= 1 and isinstance(last[-1], nn.Linear):
            return last[-1].weight
    if hasattr(model, "label_head"):
        label_head = getattr(model, "label_head")
        if hasattr(label_head, "weight"):
            return label_head.weight
    return None


def graph_laplacian_penalty(weight: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    if edges.numel() == 0:
        return weight.sum() * 0.0
    n = int(weight.shape[0])
    i = edges[:, 0]
    j = edges[:, 1]
    valid = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    if not bool(valid.any()):
        return weight.sum() * 0.0
    i = i[valid]
    j = j[valid]
    diff = weight[i] - weight[j]
    return (diff * diff).sum() / max(int(i.numel()), 1)


def _load_manifest(path: Path, images_root: Optional[Path]) -> Dict[str, Path]:
    import csv

    manifest: Dict[str, Path] = {}
    with path.expanduser().open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "study_id" not in reader.fieldnames or "image_path" not in reader.fieldnames:
            raise RuntimeError("images-csv must have study_id and image_path columns.")
        for row in reader:
            sid = str(row["study_id"]).strip()
            img_path = Path(row["image_path"].strip())
            if images_root and not img_path.is_absolute():
                img_path = images_root / img_path
            manifest[sid] = img_path
    return manifest


def _hash_manifest(study_ids: Sequence[str], image_paths: Sequence[Path]) -> str:
    hasher = hashlib.sha1()
    for sid, path in zip(study_ids, image_paths):
        hasher.update(str(sid).encode("utf-8", errors="ignore"))
        hasher.update(b"\t")
        hasher.update(str(path).encode("utf-8", errors="ignore"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _processor_recipe(processor: object) -> Dict[str, object]:
    feat = getattr(processor, "feature_extractor", None)
    if feat is None:
        return {}
    return {
        "feature_extractor": type(feat).__name__,
        "size": int(getattr(feat, "size", 0) or 0),
        "crop_size": int(getattr(feat, "crop_size", 0) or 0),
        "do_center_crop": bool(getattr(feat, "do_center_crop", False)),
        "do_resize": bool(getattr(feat, "do_resize", False)),
        "do_normalize": bool(getattr(feat, "do_normalize", False)),
    }


def _load_medclip_processor():
    from medclip import MedCLIPProcessor  # type: ignore

    return MedCLIPProcessor()


def _build_medclip_transform(processor):
    def _transform(img: Image.Image) -> torch.Tensor:
        inputs = processor(images=img, return_tensors="pt", padding=True)
        return inputs["pixel_values"].squeeze(0)

    return _transform


def _resolve_manifest_path(raw_path: str, cache_path: Path) -> Path:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate
    repo_candidate = (REPO_ROOT / candidate).expanduser()
    if repo_candidate.exists():
        return repo_candidate
    derived_candidate = (OUTPUTS_ROOT / "derived" / "manifests" / candidate.name).expanduser()
    if derived_candidate.exists():
        return derived_candidate
    fallback = (cache_path.parent / candidate).expanduser()
    return fallback


def _wrap_raw_feature_cache(path: Path, features: torch.Tensor) -> Dict[str, object]:
    meta_path = path.with_suffix(".meta.json")
    if not meta_path.exists():
        raise RuntimeError(f"Raw feature cache missing metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    manifest_raw = meta.get("manifest_path")
    if not manifest_raw:
        raise RuntimeError(f"Raw cache metadata missing manifest_path: {meta_path}")
    manifest_path = _resolve_manifest_path(str(manifest_raw), path)
    if not manifest_path.exists():
        raise RuntimeError(f"Manifest path from cache metadata not found: {manifest_path}")
    try:
        from lib.embedding_cache import load_manifest  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Failed to import cache manifest loader.") from exc
    dedup = bool(meta.get("dedup_study_ids", False))
    manifest = load_manifest(
        manifest_path,
        label_columns=[],
        missing_mode="ignore",
        uncertain_mode="ignore",
        require_paths_exist=True,
        dedup_study_ids=dedup,
    )
    manifest_hash = _hash_manifest(manifest.study_ids, manifest.image_paths)
    meta_hash = str(meta.get("manifest_hash", ""))
    if meta_hash and meta_hash != manifest_hash:
        raise RuntimeError("Raw cache manifest hash mismatch; refusing to auto-read.")
    expected_rows = int(meta.get("num_rows", len(manifest.study_ids)))
    if features.shape[0] != expected_rows:
        raise RuntimeError("Raw cache row count mismatch; refusing to auto-read.")
    if features.shape[0] != len(manifest.study_ids):
        raise RuntimeError("Raw cache rows do not match manifest length; refusing to auto-read.")
    embedding_dim = int(meta.get("embedding_dim", features.shape[1]))
    if int(features.shape[1]) != embedding_dim:
        raise RuntimeError("Raw cache embedding_dim mismatch; refusing to auto-read.")
    return {
        "features": features,
        "study_ids": list(manifest.study_ids),
        "manifest_hash": manifest_hash,
        "variant": str(meta.get("variant", "")),
        "processor": meta.get("preprocess", {}),
        "normalized": True,
        "dedup_study_ids": dedup,
        "_raw_cache": True,
    }


def _load_feature_cache(path: Path) -> Dict[str, object]:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "features" in payload and "study_ids" in payload:
        return payload
    if isinstance(payload, torch.Tensor):
        return _wrap_raw_feature_cache(path, payload)
    raise RuntimeError("Feature cache must be a dict or a raw tensor with matching .meta.json.")


def _cache_is_usable(payload: Dict[str, object], *, manifest_hash: str, variant: str, num_rows: int) -> bool:
    features = payload.get("features")
    study_ids = payload.get("study_ids")
    if not isinstance(features, torch.Tensor):
        return False
    if not isinstance(study_ids, list):
        return False
    if int(features.shape[0]) != int(num_rows) or len(study_ids) != int(num_rows):
        return False
    if str(payload.get("manifest_hash", "")) != str(manifest_hash):
        return False
    if str(payload.get("variant", "")) != str(variant):
        return False
    return True


def _compute_medclip_features(
    image_paths: Sequence[Path],
    *,
    batch_size: int,
    device: torch.device,
    variant: str,
) -> Tuple[torch.Tensor, object]:
    from lib.medclip_utils import load_medclip

    processor, model = load_medclip(device=device, variant=variant)
    features: List[torch.Tensor] = []
    total = len(image_paths)
    starts = range(0, total, batch_size)
    if tqdm is not None and _progress_enabled():
        total_batches = max(1, (total + batch_size - 1) // max(batch_size, 1))
        starts = tqdm(starts, total=total_batches, desc="MedCLIP cache", unit="batch", leave=False)
    with torch.no_grad():
        for start in starts:
            batch_paths = image_paths[start : start + batch_size]
            images = []
            for p in batch_paths:
                with Image.open(p) as img:
                    images.append(img.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt", padding=True)
            pixel_values = inputs["pixel_values"].to(device)
            feats = model.encode_image(pixel_values=pixel_values)
            features.append(feats.detach().cpu().to(dtype=torch.float32, copy=False))
    return torch.cat(features, dim=0), processor


def _ensure_medclip_feature_cache(
    cache_path: Path,
    manifest: Dict[str, Path],
    *,
    batch_size: int,
    device: torch.device,
    variant: str,
) -> Dict[str, object]:
    study_ids = list(manifest.keys())
    image_paths = [manifest[sid] for sid in study_ids]
    manifest_hash = _hash_manifest(study_ids, image_paths)

    if cache_path.exists():
        payload = _load_feature_cache(cache_path)
        if _cache_is_usable(payload, manifest_hash=manifest_hash, variant=variant, num_rows=len(study_ids)):
            return payload
        if bool(payload.get("_raw_cache")):
            raise RuntimeError("Raw cache mismatch with current manifest; refusing to overwrite.")
        print(f"[warn] cached features do not match current images manifest; using existing cache as-is: {cache_path}")
        return payload

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    feats, processor = _compute_medclip_features(
        image_paths,
        batch_size=batch_size,
        device=device,
        variant=variant,
    )
    payload = {
        "features": feats,
        "study_ids": study_ids,
        "manifest_hash": manifest_hash,
        "variant": variant,
        "processor": _processor_recipe(processor),
        "normalized": True,
    }
    torch.save(payload, cache_path)
    return payload


def build_examples(
    labels_arr: np.ndarray,
    study_ids: Sequence[str],
    manifest: Dict[str, Path],
    *,
    allowed_ids: Optional[Set[str]] = None,
    normalize_id: Optional[Callable[[str], Optional[str]]] = None,
    concept_to_region: Optional[Sequence[int]] = None,
    num_regions: int = 0,
    region_include_mask: Optional[Sequence[bool]] = None,
) -> Tuple[List[ImageExample], int]:
    examples: List[ImageExample] = []
    for sid, row in zip(study_ids, labels_arr):
        key = normalize_id(sid) if normalize_id is not None else sid
        if key is None:
            continue
        if allowed_ids is not None and key not in allowed_ids:
            continue
        img_path = manifest.get(sid)
        if img_path is None and key != sid:
            img_path = manifest.get(key)
        if img_path is None or not img_path.exists():
            continue
        concept_tensor = torch.tensor(row, dtype=torch.float32)
        region_tensor: Optional[torch.Tensor] = None
        if concept_to_region is not None and num_regions > 0:
            region_tensor = build_region_targets(
                concept_tensor.unsqueeze(0),
                concept_to_region,
                num_regions,
                masked_value=-1.0,
                default_value=-1.0,
                include_mask=region_include_mask,
            ).squeeze(0)
        examples.append(ImageExample(study_id=sid, path=img_path, concept=concept_tensor, region=region_tensor))
    if not examples:
        raise RuntimeError("No examples after alignment; check splits and paths.")
    num_concepts = labels_arr.shape[1]
    return examples, num_concepts


def build_feature_dataset(
    labels_arr: np.ndarray,
    study_ids: Sequence[str],
    features: torch.Tensor,
    feature_study_ids: Sequence[str],
    *,
    normalize_id: Optional[Callable[[str], Optional[str]]] = None,
    concept_to_region: Optional[Sequence[int]] = None,
    num_regions: int = 0,
    region_include_mask: Optional[Sequence[bool]] = None,
) -> Tuple[ConceptFeatureDataset, List[str]]:
    feature_index: Dict[str, int] = {}
    for idx, sid in enumerate(feature_study_ids):
        key = normalize_id(sid) if normalize_id is not None else sid
        if key is None:
            continue
        feature_index[key] = idx
    aligned_features: List[torch.Tensor] = []
    aligned_targets: List[np.ndarray] = []
    aligned_ids: List[str] = []
    normalized_ids: List[str] = []
    for sid, row in zip(study_ids, labels_arr):
        key = normalize_id(sid) if normalize_id is not None else sid
        if key is None:
            continue
        idx = feature_index.get(key)
        if idx is None:
            continue
        aligned_features.append(features[idx])
        aligned_targets.append(row)
        aligned_ids.append(sid)
        normalized_ids.append(key)
    if not aligned_features:
        raise RuntimeError("No cached features aligned with labels; check study_id matching.")
    features_tensor = torch.stack(aligned_features).to(dtype=torch.float32, copy=False)
    targets_tensor = torch.tensor(np.stack(aligned_targets), dtype=torch.float32)
    region_targets = None
    if concept_to_region is not None and num_regions > 0:
        region_targets = build_region_targets(
            targets_tensor,
            concept_to_region,
            num_regions,
            masked_value=-1.0,
            default_value=-1.0,
            include_mask=region_include_mask,
        )
    dataset = ConceptFeatureDataset(features_tensor, targets_tensor, aligned_ids, region_targets=region_targets)
    return dataset, normalized_ids


def build_backbone(
    backbone: str,
    num_concepts: int,
    dropout: float,
    freeze: bool,
    *,
    normalize_output: bool = False,
) -> Tuple[nn.Module, int]:
    if backbone in {"resnet18", "resnet50"}:
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if backbone == "resnet18" else models.ResNet50_Weights.IMAGENET1K_V2
        model_fn = models.resnet18 if backbone == "resnet18" else models.resnet50
        model = model_fn(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Identity()
        head = nn.Sequential(
            nn.Linear(in_features, in_features),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_concepts),
        )
        if freeze:
            for p in model.parameters():
                p.requires_grad = False
        net = nn.Sequential(model, head)
        return net, num_concepts
    else:
        # MedCLIP variants
        from lib.medclip_utils import load_medclip

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        variant = "resnet" if backbone == "medclip_resnet" else "vit"
        processor, medclip_model = load_medclip(device=device, variant=variant)
        vision = medclip_model.vision_model
        # Determine vision output dim
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        with torch.no_grad():
            out = vision(dummy)
        vision_dim = out.shape[-1] if out.ndim == 2 else out.reshape(out.shape[0], -1).shape[-1]
        head = nn.Sequential(
            nn.Linear(vision_dim, vision_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(vision_dim, num_concepts),
        )
        if freeze:
            for p in vision.parameters():
                p.requires_grad = False
        # Wrap to apply vision then head
        class MedClipWrapper(nn.Module):
            def __init__(self, vision_model, head_model, normalize: bool):
                super().__init__()
                self.vision = vision_model
                self.head = head_model
                self.normalize = normalize

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                feats = self.vision(x)
                if feats.ndim > 2:
                    feats = feats.reshape(feats.shape[0], -1)
                if self.normalize:
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                return self.head(feats)

        return MedClipWrapper(vision, head, normalize_output), num_concepts


def build_feature_head(input_dim: int, num_concepts: int, dropout: float) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_dim, input_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(input_dim, num_concepts),
    )


def train_loop(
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
    uncertain_soft_weight: float = 1.0,
    graph_reg_weight: float = 0.0,
    graph_edges: Optional[torch.Tensor] = None,
    unlabeled_loss: str = "none",
    unlabeled_weight: float = 0.0,
    unlabeled_prior: Optional[float] = None,
    unlabeled_sparsity_threshold: float = 0.5,
) -> Tuple[dict, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state: Optional[dict] = None
    best_f1 = -1.0
    patience = 0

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
            if len(batch) == 4:
                imgs, targets, region_targets, _ids = batch
            elif len(batch) == 3:
                imgs, targets, region_targets = batch
                _ids = None
            else:
                imgs, targets = batch
                region_targets = None
                _ids = None
            imgs = imgs.to(device)
            targets = targets.to(device)
            region_targets = region_targets.to(device) if isinstance(region_targets, torch.Tensor) else None
            optimizer.zero_grad()
            outputs = _forward_with_optional_gates(model, imgs, region_targets, clamp_gates)
            if isinstance(outputs, tuple):
                concept_logits = outputs[0]
                region_logits = outputs[1] if len(outputs) > 1 else None
            else:
                concept_logits = outputs
                region_logits = None
            loss = masked_bce_with_logits(concept_logits, targets, uncertain_soft_weight=uncertain_soft_weight)
            if unlabeled_weight > 0.0 and unlabeled_loss != "none":
                if unlabeled_loss == "sparsity":
                    ul_loss = unlabeled_sparsity_loss(
                        concept_logits,
                        targets,
                        ignore_value=-1.0,
                        threshold=unlabeled_sparsity_threshold,
                    )
                elif unlabeled_loss == "pu":
                    if unlabeled_prior is None:
                        pos_mask = targets == 1.0
                        neg_mask = targets == 0.0
                        denom = (pos_mask | neg_mask).sum().clamp_min(1.0)
                        prior = (pos_mask.sum().float() / denom).item()
                        prior = float(min(max(prior, 0.01), 0.95))
                    else:
                        prior = float(min(max(float(unlabeled_prior), 0.01), 0.95))
                    ul_loss = unlabeled_pu_loss(
                        concept_logits,
                        targets,
                        ignore_value=-1.0,
                        positive_value=1.0,
                        prior=prior,
                    )
                else:
                    ul_loss = concept_logits.sum() * 0.0
                loss = loss + float(unlabeled_weight) * ul_loss
            if region_targets is not None and region_logits is not None and region_loss_weight > 0.0:
                region_loss = masked_bce_with_logits(
                    region_logits,
                    region_targets,
                    uncertain_soft_weight=uncertain_soft_weight,
                )
                loss = loss + region_loss_weight * region_loss
            if graph_reg_weight > 0.0 and graph_edges is not None:
                weight = _get_concept_weight_matrix(model)
                if weight is not None:
                    loss = loss + float(graph_reg_weight) * graph_laplacian_penalty(weight, graph_edges.to(weight.device))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        probs_list: List[torch.Tensor] = []
        targets_list: List[torch.Tensor] = []
        with torch.no_grad():
            val_iter: Iterable = val_loader
            if tqdm is not None and _progress_enabled():
                val_iter = tqdm(val_loader, desc=f"val {epoch}/{epochs}", unit="batch", leave=False)
            for batch in val_iter:
                if len(batch) == 4:
                    imgs, targets, region_targets, _ids = batch
                elif len(batch) == 3:
                    imgs, targets, region_targets = batch
                    _ids = None
                else:
                    imgs, targets = batch
                    region_targets = None
                    _ids = None
                imgs = imgs.to(device)
                outputs = _forward_with_optional_gates(model, imgs, region_targets, clamp_gates)
                if isinstance(outputs, tuple):
                    concept_logits = outputs[0]
                else:
                    concept_logits = outputs
                probs_list.append(torch.sigmoid(concept_logits).cpu())
                targets_list.append(targets)
        val_probs = torch.cat(probs_list)
        val_targets = torch.cat(targets_list)
        metrics = compute_metrics(val_probs, _targets_for_metrics(val_targets), threshold=threshold, uncertainty_handling="ignore")
        mean_loss = running_loss / max(len(train_loader), 1)
        print(f"[{epoch:03d}] loss={mean_loss:.4f} f1={metrics['micro_f1']:.4f}")

        if metrics["micro_f1"] > best_f1 + 1e-4:
            best_f1 = metrics["micro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 5:
                print(f"Early stopping at epoch {epoch}")
                break
    return best_state, best_f1


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    set_seed(args.seed)

    labels_arr, study_ids, concept_names, meta = _load_labels_npz(args.labels_npz)
    labels_arr = _convert_assertion_labels(
        labels_arr,
        meta,
        unmentioned=args.concept_unmentioned,
        uncertain=args.concept_uncertain,
    )
    num_concepts = labels_arr.shape[1]

    def normalize_split_id(value: str) -> Optional[str]:
        from lib.ids import normalize_id as normalize_generic_id

        text = str(value).strip()
        if not text:
            return None
        if args.study_id_strip_prefix and text.startswith(args.study_id_strip_prefix):
            text = text[len(args.study_id_strip_prefix) :]
        return normalize_generic_id(text)

    concept_to_region: Optional[List[int]] = None
    region_names: Optional[List[str]] = None
    num_regions = 0
    if args.region_map:
        region_names, concept_to_region = load_region_map(args.region_map, num_concepts)
        num_regions = len(region_names)
    region_include_mask: Optional[List[bool]] = None
    if concept_to_region is not None and concept_names is not None and len(concept_names) == num_concepts:
        normality_mask = normality_concept_mask(concept_names)
        if any(normality_mask):
            region_include_mask = [not flag for flag in normality_mask]
            print(f"[info] excluding {sum(normality_mask)} normality concepts from region targets")

    manifest = _load_manifest(args.images_csv, args.images_root)
    train_ids = load_split_ids(
        args.split_csv,
        "study_id",
        args.split_column,
        args.split_target,
        normalize_id=normalize_split_id,
    )
    val_ids = load_split_ids(
        args.split_csv,
        "study_id",
        args.split_column,
        args.val_split_target,
        normalize_id=normalize_split_id,
    )
    if not train_ids:
        raise RuntimeError(f"No '{args.split_target}' IDs found in {args.split_csv}.")
    if not val_ids:
        raise RuntimeError(f"No '{args.val_split_target}' IDs found in {args.split_csv}.")
    overlap = train_ids & val_ids
    if overlap:
        sample = sorted(overlap)[:10]
        raise RuntimeError(f"Train/val splits overlap after normalization (sample={sample}).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cached_features = args.image_features is not None
    use_medclip_processor = bool(args.medclip_processor) or use_cached_features

    train_ds: Dataset
    val_ds: Dataset
    full_ds: Optional[Dataset] = None

    def _indices_for_ids(ids: Set[str], normalized_ids: Sequence[str]) -> List[int]:
        return [idx for idx, sid in enumerate(normalized_ids) if sid in ids]

    if use_cached_features:
        if args.backbone not in {"medclip_resnet", "medclip_vit"}:
            raise RuntimeError("--image-features only supports MedCLIP backbones.")
        if not args.freeze_backbone:
            raise RuntimeError("--image-features requires --freeze-backbone (cached embeddings assume frozen backbone).")
        variant = "resnet" if args.backbone == "medclip_resnet" else "vit"
        cache_payload = _load_feature_cache(args.image_features)
        if cache_payload.get("_raw_cache"):
            if str(cache_payload.get("variant", "")) != variant:
                raise RuntimeError("Raw cache variant mismatch; refusing to use.")
            try:
                from lib.embedding_cache import load_manifest  # type: ignore
            except Exception as exc:  # pragma: no cover
                raise RuntimeError("Failed to import cache manifest loader.") from exc
            dedup = bool(cache_payload.get("dedup_study_ids", False))
            manifest_data = load_manifest(
                args.images_csv,
                label_columns=[],
                missing_mode="ignore",
                uncertain_mode="ignore",
                require_paths_exist=True,
                dedup_study_ids=dedup,
            )
            manifest_hash = _hash_manifest(manifest_data.study_ids, manifest_data.image_paths)
            if manifest_hash != str(cache_payload.get("manifest_hash", "")):
                raise RuntimeError("Raw cache manifest hash mismatch; refusing to use.")
            if len(manifest_data.study_ids) != len(cache_payload.get("study_ids", [])):
                raise RuntimeError("Raw cache row count mismatch; refusing to use.")
        else:
            cache_payload = _ensure_medclip_feature_cache(
                args.image_features,
                manifest,
                batch_size=args.batch_size,
                device=device,
                variant=variant,
            )
        features = cache_payload["features"]
        feature_ids = cache_payload["study_ids"]
        if not isinstance(features, torch.Tensor) or not isinstance(feature_ids, list):
            raise RuntimeError("Feature cache payload is missing features or study_ids.")
        feature_dim = int(features.shape[1])
        dataset, normalized_ids = build_feature_dataset(
            labels_arr,
            study_ids,
            features,
            feature_ids,
            normalize_id=normalize_split_id,
            concept_to_region=concept_to_region,
            num_regions=num_regions,
            region_include_mask=region_include_mask,
        )
        del features
        del cache_payload

        train_idx = _indices_for_ids(train_ids, normalized_ids)
        val_idx = _indices_for_ids(val_ids, normalized_ids)
        if not train_idx:
            raise RuntimeError("No training rows after aligning cached features with split IDs.")
        if not val_idx:
            raise RuntimeError("No validation rows after aligning cached features with split IDs.")
        train_ds = Subset(dataset, train_idx)
        val_ds = Subset(dataset, val_idx)

        if args.emit_predictions:
            try:
                test_ids = load_split_ids(
                    args.split_csv,
                    "study_id",
                    args.split_column,
                    "test",
                    normalize_id=normalize_split_id,
                )
            except Exception:
                test_ids = set()
            allowed_full = set().union(train_ids, val_ids, test_ids)
            full_idx = _indices_for_ids(allowed_full, normalized_ids)
            full_ds = Subset(dataset, full_idx)

        head = build_feature_head(feature_dim, num_concepts, args.dropout)
        if args.region_map and concept_to_region is not None:
            hier_head = HierarchicalCBMHead(
                input_dim=num_concepts,
                num_labels=num_concepts,
                concept_to_region=concept_to_region,
                num_regions=num_regions,
                dropout=args.dropout,
                gate_floor=args.gate_floor,
                gate_temperature=args.gate_temperature,
            )

            class Wrapped(nn.Module):
                def __init__(self, feature_head, head):
                    super().__init__()
                    self.feature_head = feature_head
                    self.head = head

                def forward(
                    self, x: torch.Tensor, region_targets: Optional[torch.Tensor] = None, clamp_regions: bool = False
                ):
                    feats = self.feature_head(x)
                    return self.head(feats, region_targets=region_targets, clamp_regions=clamp_regions)

            model = Wrapped(head, hier_head).to(device)
        else:
            model = head.to(device)
    else:
        train_examples, _ = build_examples(
            labels_arr,
            study_ids,
            manifest,
            allowed_ids=train_ids,
            normalize_id=normalize_split_id,
            concept_to_region=concept_to_region,
            num_regions=num_regions,
            region_include_mask=region_include_mask,
        )
        val_examples, _ = build_examples(
            labels_arr,
            study_ids,
            manifest,
            allowed_ids=val_ids,
            normalize_id=normalize_split_id,
            concept_to_region=concept_to_region,
            num_regions=num_regions,
            region_include_mask=region_include_mask,
        )

        if args.backbone in {"medclip_resnet", "medclip_vit"} and use_medclip_processor:
            processor = _load_medclip_processor()
            transform = _build_medclip_transform(processor)
        else:
            transform = transforms.Compose(
                [
                    transforms.Resize((args.image_size, args.image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )

        train_ds = ConceptImageDataset(train_examples, transform)
        val_ds = ConceptImageDataset(val_examples, transform)

        if args.emit_predictions:
            full_examples = train_examples + val_examples
            # Also emit predictions for the test split when available, so downstream CBM evaluation
            # can be run on held-out test labels without retraining the concept predictor.
            try:
                test_ids = load_split_ids(
                    args.split_csv,
                    "study_id",
                    args.split_column,
                    "test",
                    normalize_id=normalize_split_id,
                )
            except Exception:
                test_ids = set()
            if test_ids:
                try:
                    test_examples, _ = build_examples(
                        labels_arr,
                        study_ids,
                        manifest,
                        allowed_ids=test_ids,
                        normalize_id=normalize_split_id,
                        concept_to_region=concept_to_region,
                        num_regions=num_regions,
                        region_include_mask=region_include_mask,
                    )
                    full_examples = full_examples + test_examples
                except Exception as exc:
                    print(f"[warn] failed to build test examples for prediction emission: {exc}")
            full_ds = ConceptImageDataset(full_examples, transform)

        backbone_model, _ = build_backbone(
            args.backbone,
            num_concepts,
            args.dropout,
            args.freeze_backbone,
            normalize_output=use_medclip_processor,
        )

        if args.region_map and concept_to_region is not None:
            head = HierarchicalCBMHead(
                input_dim=num_concepts,
                num_labels=num_concepts,
                concept_to_region=concept_to_region,
                num_regions=num_regions,
                dropout=args.dropout,
                gate_floor=args.gate_floor,
                gate_temperature=args.gate_temperature,
            )
            # Wrap: first backbone -> concept logits -> gated head
            class Wrapped(nn.Module):
                def __init__(self, backbone, head):
                    super().__init__()
                    self.backbone = backbone
                    self.head = head

                def forward(
                    self, x: torch.Tensor, region_targets: Optional[torch.Tensor] = None, clamp_regions: bool = False
                ):
                    feats = self.backbone(x)
                    return self.head(feats, region_targets=region_targets, clamp_regions=clamp_regions)

            model = Wrapped(backbone_model, head).to(device)
        else:
            model = backbone_model.to(device)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    graph_edges = None
    if args.graph_reg_edges:
        graph_edges = _load_graph_edges(args.graph_reg_edges)
    elif args.graph_reg_source == "region_chain" and concept_to_region is not None:
        graph_edges = _region_chain_edges(concept_to_region)

    best_state, best_f1 = train_loop(
        model,
        train_loader,
        val_loader,
        args.epochs,
        args.lr,
        device,
        args.threshold,
        region_loss_weight=args.region_loss_weight if concept_to_region is not None else 0.0,
        clamp_gates=args.clamp_gates,
        uncertain_soft_weight=args.concept_uncertain_weight if args.concept_uncertain == "soft" else 1.0,
        graph_reg_weight=args.graph_reg_weight,
        graph_edges=graph_edges,
        unlabeled_loss=args.unlabeled_loss,
        unlabeled_weight=args.unlabeled_weight,
        unlabeled_prior=args.unlabeled_prior,
        unlabeled_sparsity_threshold=args.unlabeled_sparsity_threshold,
    )

    args.output_dir.expanduser().mkdir(parents=True, exist_ok=True)
    if best_state:
        model.load_state_dict(best_state)
        torch.save(best_state, args.output_dir / "best_model.pt")
    concept_metrics, concept_auc, region_metrics, region_auc, concept_per_region, plausibility_payload = evaluate_model(
        model,
        val_loader,
        device,
        args.threshold,
        args.clamp_gates,
        concept_to_region=concept_to_region,
        region_names=region_names if args.region_map else None,
    )
    metrics_path = args.output_dir / "concept_predictor_metrics.json"
    metrics_payload = {
        "best_micro_f1": best_f1,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "unlabeled_loss": args.unlabeled_loss,
        "unlabeled_weight": args.unlabeled_weight,
        "unlabeled_prior": args.unlabeled_prior,
        "unlabeled_sparsity_threshold": args.unlabeled_sparsity_threshold,
        "concept_metrics": concept_metrics,
        "concept_auc": concept_auc,
        "region_metrics": region_metrics,
        "region_auc": region_auc,
        "concept_per_region": concept_per_region,
        "plausibility": plausibility_payload,
        "threshold": args.threshold,
        "region_loss_weight": args.region_loss_weight if concept_to_region is not None else 0.0,
        "clamp_gates": bool(args.clamp_gates),
        "gate_floor": float(args.gate_floor) if concept_to_region is not None else 0.0,
        "gate_temperature": float(args.gate_temperature) if concept_to_region is not None else 1.0,
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)
    print(f"Best F1: {best_f1:.4f}")
    print(f"[done] metrics -> {metrics_path}")

    if args.emit_predictions:
        if full_ds is None:
            raise RuntimeError("emit_predictions requested but full dataset was not prepared.")
        emit_predictions_jsonl(model, full_ds, device, args.emit_predictions, args.batch_size, args.clamp_gates)
        print(f"[done] predictions -> {args.emit_predictions}")


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    clamp_gates: bool,
    concept_to_region: Optional[Sequence[int]] = None,
    region_names: Optional[List[str]] = None,
) -> Tuple[
    Dict[str, float],
    Optional[Dict[str, Dict[str, float]]],
    Optional[Dict[str, float]],
    Optional[Dict[str, Dict[str, float]]],
    Optional[Dict[str, Dict[str, Dict[str, float]]]],
    Optional[Dict[str, object]],
]:
    """Compute concept metrics, optional region metrics, and per-region concept metrics on a loader."""
    model.eval()
    concept_probs: List[torch.Tensor] = []
    concept_targets: List[torch.Tensor] = []
    region_probs: List[torch.Tensor] = []
    region_targets: List[torch.Tensor] = []
    plausibility_payload: Optional[Dict[str, object]] = None
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                imgs, targets, reg_targets, _ids = batch
            elif len(batch) == 3:
                imgs, targets, reg_targets = batch
                _ids = None
            else:
                imgs, targets = batch
                reg_targets = None
                _ids = None
            imgs = imgs.to(device)
            outputs = _forward_with_optional_gates(model, imgs, reg_targets, clamp_gates)
            if isinstance(outputs, tuple):
                concept_logits = outputs[0]
                region_logits = outputs[1] if len(outputs) > 1 else None
                region_probs_batch = outputs[2] if len(outputs) > 2 else None
            else:
                concept_logits = outputs
                region_logits = None
                region_probs_batch = None
            concept_probs.append(torch.sigmoid(concept_logits).cpu())
            concept_targets.append(targets)
            if isinstance(reg_targets, torch.Tensor) and region_logits is not None:
                if region_probs_batch is None:
                    region_probs_batch = torch.sigmoid(region_logits)
                region_probs.append(region_probs_batch.detach().cpu())
                region_targets.append(reg_targets)

    concept_probs_tensor = torch.cat(concept_probs)
    concept_targets_tensor = torch.cat(concept_targets)
    concept_targets_metric = _targets_for_metrics(concept_targets_tensor)
    concept_metrics = compute_metrics(
        concept_probs_tensor,
        concept_targets_metric,
        threshold=threshold,
        uncertainty_handling="ignore",
    )
    concept_auc = compute_auc_scores(concept_probs_tensor, concept_targets_metric)
    region_metrics = None
    region_auc = None
    concept_per_region: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None
    region_probs_tensor: Optional[torch.Tensor] = None
    region_targets_tensor: Optional[torch.Tensor] = None
    if concept_to_region is not None:
        mapping = torch.tensor(concept_to_region, dtype=torch.long)
        unique_regions = [r for r in mapping.unique().tolist() if r >= 0]
        concept_per_region = {}
        for r_idx in unique_regions:
            mask = mapping == r_idx
            if not mask.any():
                continue
            region_name = region_names[r_idx] if region_names and r_idx < len(region_names) else str(r_idx)
            region_probs_concepts = concept_probs_tensor[:, mask]
            region_targets_concepts = _targets_for_metrics(concept_targets_tensor[:, mask])
            concept_per_region[region_name] = {
                "f1": compute_metrics(
                    region_probs_concepts,
                    region_targets_concepts,
                    threshold=threshold,
                    uncertainty_handling="ignore",
                ),
                "auc": compute_auc_scores(region_probs_concepts, region_targets_concepts),
            }

    if region_probs and region_targets:
        region_probs_tensor = torch.cat(region_probs)
        region_targets_tensor = torch.cat(region_targets)
        region_targets_metric = _targets_for_metrics(region_targets_tensor)
        region_metrics = compute_metrics(
            region_probs_tensor,
            region_targets_metric,
            threshold=threshold,
            uncertainty_handling="ignore",
        )
        region_auc = compute_auc_scores(region_probs_tensor, region_targets_metric)
    if concept_to_region is not None and region_probs_tensor is not None:
        plausibility_payload = compute_plausibility(
            concept_probs_tensor, region_probs_tensor, concept_to_region, threshold=threshold, region_names=region_names
        )
    return concept_metrics, concept_auc, region_metrics, region_auc, concept_per_region, plausibility_payload


def emit_predictions_jsonl(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    out_path: Path,
    batch_size: int,
    clamp_gates: bool,
) -> None:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    model.eval()
    out_path = out_path.expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    iterator: Iterable = loader
    if tqdm is not None and _progress_enabled():
        iterator = tqdm(loader, total=len(loader), desc="emit preds", unit="batch", leave=False)
    with out_path.open("w", encoding="utf-8") as handle, torch.no_grad():
        for batch in iterator:
            if len(batch) == 4:
                imgs, _targets, reg_targets, study_ids = batch
            elif len(batch) == 3:
                imgs, _targets, reg_targets = batch
                study_ids = [None] * len(imgs)
            else:
                imgs, _targets = batch
                reg_targets = None
                study_ids = [None] * len(imgs)
            imgs = imgs.to(device)
            outputs = _forward_with_optional_gates(model, imgs, reg_targets, clamp_gates)
            region_probs_batch = None
            if isinstance(outputs, tuple):
                concept_logits = outputs[0]
                region_logits = outputs[1] if len(outputs) > 1 else None
                region_probs_batch = outputs[2] if len(outputs) > 2 else None
                if region_probs_batch is None and region_logits is not None:
                    region_probs_batch = torch.sigmoid(region_logits)
            else:
                concept_logits = outputs
            concept_probs = torch.sigmoid(concept_logits).cpu()
            region_probs_cpu = region_probs_batch.detach().cpu() if region_probs_batch is not None else None
            for i, sid in enumerate(study_ids):
                record = {"study_id": str(sid) if sid is not None else str(i), "probs": concept_probs[i].tolist()}
                if region_probs_cpu is not None:
                    record["region_probs"] = region_probs_cpu[i].tolist()
                handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
