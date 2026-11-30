"""Shared helpers for CBM benchmark baselines (LaBo / AdaCBM / Post-hoc CBM)."""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from lib.medclip_utils import load_medclip

try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None


CHEXPERT5_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
]


@dataclass(frozen=True)
class ManifestData:
    study_ids: List[str]
    image_paths: List[Path]
    targets: torch.Tensor  # [N, C] float32 in {0,1,-1}


def _open_maybe_gzip(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _parse_label(raw: str | None, *, missing_mode: str, uncertain_mode: str) -> float:
    if raw is None:
        return -1.0 if missing_mode == "ignore" else 0.0
    s = str(raw).strip()
    if s == "":
        return -1.0 if missing_mode == "ignore" else 0.0
    try:
        value = float(s)
    except ValueError:
        return -1.0 if missing_mode == "ignore" else 0.0
    if value == -1.0:
        if uncertain_mode == "ignore":
            return -1.0
        return 1.0 if uncertain_mode == "positive" else 0.0
    return 1.0 if value > 0 else 0.0


def load_manifest(
    csv_path: Path,
    *,
    label_columns: Sequence[str],
    study_id_column: str = "study_id",
    image_path_column: str = "image_path",
    missing_mode: str = "ignore",
    uncertain_mode: str = "ignore",
    limit: Optional[int] = None,
    require_paths_exist: bool = True,
    allowed_study_ids: Optional[set[str]] = None,
    dedup_study_ids: bool = False,
) -> ManifestData:
    """Load a CheXpert-style manifest CSV (study_id,image_path,labels...)."""
    study_ids: List[str] = []
    image_paths: List[Path] = []
    targets: List[List[float]] = []
    limit_n = int(limit) if limit is not None else None

    seen: set[str] = set()
    with _open_maybe_gzip(csv_path.expanduser()) as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise RuntimeError(f"{csv_path} appears to have no header.")
        missing_cols = [c for c in [study_id_column, image_path_column, *label_columns] if c not in reader.fieldnames]
        if missing_cols:
            raise RuntimeError(f"Missing columns in {csv_path}: {missing_cols}")
        for row in reader:
            if limit_n is not None and len(study_ids) >= limit_n:
                break
            sid = str(row[study_id_column]).strip()
            img_raw = str(row[image_path_column]).strip()
            if not sid or not img_raw:
                continue
            if allowed_study_ids is not None and sid not in allowed_study_ids:
                continue
            if dedup_study_ids:
                if sid in seen:
                    continue
                seen.add(sid)
            img_path = Path(img_raw).expanduser()
            if require_paths_exist and not img_path.exists():
                continue
            label_vec = [_parse_label(row.get(col), missing_mode=missing_mode, uncertain_mode=uncertain_mode) for col in label_columns]
            study_ids.append(sid)
            image_paths.append(img_path)
            targets.append(label_vec)

    if not study_ids:
        raise RuntimeError(f"No rows loaded from {csv_path} (after filtering missing paths={require_paths_exist}).")
    return ManifestData(study_ids=study_ids, image_paths=image_paths, targets=torch.tensor(targets, dtype=torch.float32))


def split_indices(n: int, *, val_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if not 0.0 < val_frac < 1.0:
        raise ValueError("--val-frac must be between 0 and 1.")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(int(n))
    pivot = max(1, int(round(val_frac * n)))
    val_idx = perm[:pivot]
    train_idx = perm[pivot:]
    if train_idx.size == 0:
        train_idx = val_idx[:1]
        val_idx = val_idx[1:]
    if val_idx.size == 0:
        raise RuntimeError("Validation split is empty; reduce --val-frac or provide more data.")
    return train_idx, val_idx


def load_medclip_for_embeddings(*, device: torch.device, variant: str) -> tuple[Any, Any]:
    processor, model = load_medclip(device=device, variant=variant)
    model.eval()
    return processor, model


def _progress_enabled() -> bool:
    # Default: show a progress bar when attached to a TTY.
    # Users can force on/off via SHOW_PROGRESS.
    flag = os.environ.get("SHOW_PROGRESS", "").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    return bool(getattr(sys.stderr, "isatty", lambda: False)())


def _safe_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_or_compute_image_embeddings(
    processor: Any,
    model: Any,
    image_paths: Sequence[Path],
    *,
    batch_size: int,
    device: torch.device,
    cache_path: Optional[Path] = None,
    resume: bool = True,
) -> torch.Tensor:
    """Load cached image embeddings or compute them (with resumable caching).

    When cache_path is provided, this function:
      - loads `cache_path` if present and compatible, else
      - writes a resumable `.npy` memmap alongside a progress JSON, then
      - emits the final `.pt` tensor at `cache_path`.

    This avoids losing hours of work if the process crashes mid-embedding.
    """
    if cache_path is None:
        return embed_images(processor, model, image_paths, batch_size=batch_size, device=device)

    cache_path = cache_path.expanduser()
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        if isinstance(cached, torch.Tensor) and cached.ndim == 2 and cached.shape[0] == len(image_paths):
            return cached

    # Resumable intermediate artifacts.
    npy_path = cache_path.with_suffix(".npy")
    meta_path = cache_path.with_suffix(".npy.progress.json")

    total = int(len(image_paths))
    completed = 0
    embed_dim: Optional[int] = None
    if resume and meta_path.exists() and npy_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if int(meta.get("num_rows", -1)) == total:
                completed = int(meta.get("completed", 0))
                embed_dim = int(meta.get("embed_dim")) if meta.get("embed_dim") is not None else None
        except Exception:
            completed = 0
            embed_dim = None

    def _embed_batch(paths: Sequence[Path]) -> torch.Tensor:
        images = []
        for p in paths:
            with Image.open(p) as img:
                images.append(img.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(device)
        feats = model.encode_image(pixel_values=pixel_values)
        return feats.detach().cpu().to(dtype=torch.float32, copy=False)

    # Allocate memmap if missing or incompatible.
    arr = None
    if npy_path.exists() and embed_dim is not None:
        try:
            arr = np.lib.format.open_memmap(npy_path, mode="r+", dtype=np.float32, shape=(total, embed_dim))
        except Exception:
            arr = None
            completed = 0
            embed_dim = None
    if arr is None:
        # Start from scratch: compute first batch to learn embedding dimension.
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        first = _embed_batch(image_paths[: min(batch_size, total)])
        embed_dim = int(first.shape[1])
        arr = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.float32, shape=(total, embed_dim))
        arr[: first.shape[0]] = first.numpy()
        completed = int(first.shape[0])
        _safe_write_json(meta_path, {"num_rows": total, "embed_dim": embed_dim, "completed": completed})

    # Resume remaining batches.
    start_idx = int(completed)
    if start_idx < 0 or start_idx > total:
        start_idx = 0
    starts = range(start_idx, total, batch_size)
    if tqdm is not None:
        starts = tqdm(
            starts,
            total=int(math.ceil(total / max(int(batch_size), 1))),
            initial=int(start_idx / max(int(batch_size), 1)),
            desc=f"Embedding images ({cache_path.stem})",
            unit="batch",
            disable=not _progress_enabled(),
        )
    for start in starts:
        end = min(start + batch_size, total)
        feats = _embed_batch(image_paths[start:end])
        arr[start:end] = feats.numpy()
        completed = end
        _safe_write_json(meta_path, {"num_rows": total, "embed_dim": embed_dim, "completed": completed})
    arr.flush()

    # Emit final .pt (atomically) and clean up intermediates.
    final = torch.from_numpy(np.asarray(arr)).contiguous()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save(final, tmp_pt)
    tmp_pt.replace(cache_path)
    try:
        meta_path.unlink(missing_ok=True)  # type: ignore[arg-type]
        npy_path.unlink(missing_ok=True)  # type: ignore[arg-type]
    except Exception:
        pass
    return final


@torch.no_grad()
def embed_images(
    processor: Any,
    model: Any,
    image_paths: Sequence[Path],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    embs: List[torch.Tensor] = []
    total = int(len(image_paths))
    starts = range(0, total, batch_size)
    if tqdm is not None:
        starts = tqdm(
            starts,
            total=int(math.ceil(total / max(int(batch_size), 1))),
            desc="Embedding images",
            unit="batch",
            disable=not _progress_enabled(),
        )
    for start in starts:
        batch_paths = image_paths[start : start + batch_size]
        images = []
        for p in batch_paths:
            with Image.open(p) as img:
                images.append(img.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(device)
        feats = model.encode_image(pixel_values=pixel_values)
        embs.append(feats.detach().cpu())
    return torch.cat(embs, dim=0)


@torch.no_grad()
def embed_texts(
    processor: Any,
    model: Any,
    texts: Sequence[str],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    embs: List[torch.Tensor] = []
    total = int(len(texts))
    starts = range(0, total, batch_size)
    if tqdm is not None:
        starts = tqdm(
            starts,
            total=int(math.ceil(total / max(int(batch_size), 1))),
            desc="Embedding texts",
            unit="batch",
            disable=not _progress_enabled(),
        )
    for start in starts:
        batch_texts = list(texts[start : start + batch_size])
        inputs = processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        feats = model.text_model(input_ids, attention_mask)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        embs.append(feats.detach().cpu())
    return torch.cat(embs, dim=0)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _mean_std(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    cleaned = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not cleaned:
        return None, None
    arr = np.asarray(cleaned, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    return mean, std


def aggregate_metrics(per_seed: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate a list of compute_metrics()-style dicts into mean/std."""
    if not per_seed:
        raise ValueError("per_seed must be non-empty.")

    keys = set().union(*(m.keys() for m in per_seed))
    mean: Dict[str, Any] = {}
    std: Dict[str, Any] = {}

    for key in sorted(keys):
        values = [m.get(key) for m in per_seed]
        if all(isinstance(v, (int, float)) or v is None for v in values):
            m, s = _mean_std([v for v in values if v is not None])
            mean[key] = m
            std[key] = s
            continue
        if all(isinstance(v, list) or v is None for v in values):
            lists = [v for v in values if isinstance(v, list)]
            if not lists:
                mean[key] = None
                std[key] = None
                continue
            max_len = max(len(v) for v in lists)
            mean_list: List[Optional[float]] = []
            std_list: List[Optional[float]] = []
            for i in range(max_len):
                vi = []
                for v in lists:
                    if i >= len(v):
                        continue
                    val = v[i]
                    if val is None:
                        continue
                    vi.append(float(val))
                m_i, s_i = _mean_std(vi)
                mean_list.append(m_i)
                std_list.append(s_i)
            mean[key] = mean_list
            std[key] = std_list
            continue
        # Fallback: keep the first value.
        mean[key] = values[0]
        std[key] = None

    return {"mean": mean, "std": std}
