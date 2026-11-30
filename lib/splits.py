"""Shared helpers for working with split CSVs (train/val/test)."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from lib.io import open_text


_TAGS: Dict[str, Set[str]] = {
    "train": {"train", "training"},
    "val": {"val", "valid", "validation", "validate", "dev"},
    "test": {"test", "eval", "evaluation"},
}


def split_tags_for(target: str) -> Set[str]:
    target_norm = str(target).strip().lower()
    return set(_TAGS.get(target_norm, {target_norm}))


def read_split_map(
    split_csv: Path,
    id_col: str,
    split_col: str,
    *,
    normalize_id: Optional[Callable[[str], Optional[str]]] = None,
) -> Dict[str, str]:
    """Return a mapping study_id -> split tag (lowercased)."""
    split_map: Dict[str, str] = {}
    with open_text(split_csv) as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or id_col not in reader.fieldnames or split_col not in reader.fieldnames:
            missing = [col for col in (id_col, split_col) if not reader.fieldnames or col not in reader.fieldnames]
            raise RuntimeError(f"Missing split columns in {split_csv}: {missing}")
        for row in reader:
            sid = str(row[id_col]).strip()
            if not sid:
                continue
            if normalize_id is not None:
                sid_norm = normalize_id(sid)
                if sid_norm is None:
                    continue
                sid = sid_norm
            split_map[sid] = str(row[split_col]).strip().lower()
    return split_map


def load_split_ids(
    split_csv: Path,
    id_col: str,
    split_col: str,
    target: str,
    *,
    normalize_id: Optional[Callable[[str], Optional[str]]] = None,
) -> Set[str]:
    """Load the set of IDs whose split matches the given target (with common aliases)."""
    allowed_tags = split_tags_for(target)
    allowed: Set[str] = set()
    with open_text(split_csv) as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or id_col not in reader.fieldnames or split_col not in reader.fieldnames:
            missing = [col for col in (id_col, split_col) if not reader.fieldnames or col not in reader.fieldnames]
            raise RuntimeError(f"Missing split columns in {split_csv}: {missing}")
        for row in reader:
            sid = str(row[id_col]).strip()
            split_val = str(row[split_col]).strip().lower()
            if not sid or not split_val:
                continue
            if normalize_id is not None:
                sid_norm = normalize_id(sid)
                if sid_norm is None:
                    continue
                sid = sid_norm
            if split_val in allowed_tags:
                allowed.add(sid)
    return allowed


def train_val_indices(
    ids: Sequence[str],
    split_map: Mapping[str, str],
    *,
    train_target: str = "train",
    val_target: str = "val",
) -> Tuple[List[int], List[int], int]:
    """Return (train_indices, val_indices, skipped_count) for a list of IDs."""
    train_tags = split_tags_for(train_target)
    val_tags = split_tags_for(val_target)
    train_indices: List[int] = []
    val_indices: List[int] = []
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
        else:
            skipped += 1
    return train_indices, val_indices, skipped
