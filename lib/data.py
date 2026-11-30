"""Data utilities shared across scripts."""
from __future__ import annotations

import random
from typing import Callable, List, Optional, Tuple

import torch


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def align_data(
    pred_ids: List[str],
    pred_tensor: torch.Tensor,
    label_ids: List[str],
    label_tensor: torch.Tensor,
    *,
    normalize_id: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    """Align prediction rows to label rows by shared study id."""
    pred_map = {}
    collisions = {}
    for idx, sid in enumerate(pred_ids):
        key = normalize_id(sid) if normalize_id is not None else sid
        if key is None:
            continue
        if normalize_id is not None:
            collisions.setdefault(key, []).append(sid)
        pred_map.setdefault(key, idx)
    if normalize_id is not None:
        dup_keys = [key for key, sources in collisions.items() if len(sources) > 1]
        if dup_keys:
            sample = {key: collisions[key][:3] for key in dup_keys[:5]}
            raise RuntimeError(f"Duplicate prediction IDs after normalization: {sample}")
    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    aligned_ids: List[str] = []
    for sid, y in zip(label_ids, label_tensor):
        key = normalize_id(sid) if normalize_id is not None else sid
        if key is None:
            continue
        idx = pred_map.get(key)
        if idx is None:
            continue
        xs.append(pred_tensor[idx])
        ys.append(y)
        aligned_ids.append(key)
    if not xs:
        raise RuntimeError("No overlapping study IDs between predictions and labels.")
    return aligned_ids, torch.stack(xs), torch.stack(ys)
