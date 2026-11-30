"""CBM-related shared utilities (models, IO, region gating)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from lib.io import open_text
from lib.labels import CHEXPERT_LABELS


NORMALITY_CONCEPT_PATTERN = re.compile(
    r"(?:\bnormal\b|\bnormality\b|no acute|no significant|no abnormal(?:ity)?|unremarkable|\bclear\b)",
    re.IGNORECASE,
)


def normality_concept_mask(concept_names: Sequence[str]) -> List[bool]:
    """Return a boolean mask marking "normality / no acute disease" concepts by name."""
    return [bool(NORMALITY_CONCEPT_PATTERN.search(str(name))) for name in concept_names]


def load_concept_names(path: Path) -> List[str]:
    """Load concept names from a concept_index JSON (list or {'concepts': ...})."""
    data = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if isinstance(data, dict):
        concepts = data.get("concepts") if "concepts" in data else None
    else:
        concepts = data
    if not concepts:
        raise RuntimeError(f"No concepts found in {path}")
    if isinstance(concepts[0], dict):
        names = [c.get("name") for c in concepts if c.get("name")]
    else:
        names = [str(c) for c in concepts]
    if not names:
        raise RuntimeError(f"No concept names found in {path}")
    return names


def load_predictions(
    path: Path,
    concept_names: Optional[List[str]] = None,
    positive_assertions: Sequence[str] = ("present",),
    study_id_strip_prefix: Optional[str] = None,
) -> Tuple[List[str], torch.Tensor]:
    """
    Load concept probabilities from a JSONL file.

    Supports two formats:
      1) {"study_id": ..., "probs": [...]} (direct probabilities)
      2) {"study_id": ..., "concepts": [...]} where concepts come from a pruned study_concepts*.jsonl;
         in this case, concept_names must be provided to build a binary vector (assertion in positive_assertions -> 1).
    """
    ids: List[str] = []
    rows: List[torch.Tensor] = []
    name_to_index: Optional[Dict[str, int]] = None
    if concept_names is not None:
        name_to_index = {name: idx for idx, name in enumerate(concept_names)}
        if len(name_to_index) != len(concept_names):
            raise RuntimeError("Duplicate concept names in concept index.")
    positive_set = {a.lower() for a in positive_assertions}

    with path.expanduser().open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sid_raw = str(record["study_id"])
            if study_id_strip_prefix and sid_raw.startswith(study_id_strip_prefix):
                sid = sid_raw[len(study_id_strip_prefix) :]
            else:
                sid = sid_raw
            if "probs" in record:
                vec = torch.tensor(record["probs"], dtype=torch.float32)
            elif "concepts" in record and name_to_index is not None:
                vec = torch.zeros(len(concept_names), dtype=torch.float32)
                for concept_entry in record.get("concepts", []):
                    name = concept_entry.get("concept")
                    if name is None:
                        continue
                    idx = name_to_index.get(name)
                    if idx is None:
                        continue
                    assertion = (concept_entry.get("assertion") or "").lower()
                    if assertion in positive_set:
                        vec[idx] = 1.0
            else:
                raise RuntimeError(
                    "Predictions JSONL must contain 'probs' or 'concepts'. "
                    "When using study_concepts JSONL, provide --concept-index."
                )
            ids.append(sid)
            rows.append(vec)
    if not rows:
        raise RuntimeError(f"No prediction rows found in {path}")
    return ids, torch.stack(rows)


def load_labels(
    path: Path,
    study_id_column: str,
    label_columns: Sequence[str],
    *,
    missing_mode: str = "ignore",
    uncertain_mode: str = "ignore",
) -> Tuple[List[str], torch.Tensor]:
    """Load study labels from a CSV file."""
    rows: List[torch.Tensor] = []
    ids: List[str] = []

    def _normalize_label(raw: str) -> float:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return -1.0 if missing_mode == "ignore" else 0.0
        if value != value:  # NaN
            return -1.0 if missing_mode == "ignore" else 0.0
        if value == -1.0:
            if uncertain_mode == "ignore":
                return -1.0
            return 1.0 if uncertain_mode == "positive" else 0.0
        return 1.0 if value > 0 else 0.0

    with open_text(path) as handle:
        reader = csv.DictReader(handle)
        missing = [col for col in label_columns if col not in reader.fieldnames]
        if missing:
            raise RuntimeError(f"Missing label columns in {path}: {missing}")
        for row in reader:
            ids.append(str(row[study_id_column]))
            rows.append(torch.tensor([_normalize_label(row[col]) for col in label_columns], dtype=torch.float32))
    if not rows:
        raise RuntimeError(f"No label rows found in {path}")
    return ids, torch.stack(rows)


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_value: float = -1.0,
    uncertain_soft_weight: float = 1.0,
    uncertain_value: float = 0.5,
) -> torch.Tensor:
    """Binary cross-entropy with support for masked targets and optional down-weighted soft targets."""
    mask = targets != ignore_value
    if not mask.any():
        return logits.sum() * 0.0
    weights = torch.ones_like(targets, dtype=logits.dtype)
    if uncertain_soft_weight != 1.0:
        weights = torch.where(
            targets == uncertain_value,
            torch.full_like(weights, float(uncertain_soft_weight)),
            weights,
        )
    effective_targets = torch.where(mask, targets.clamp(0.0, 1.0), torch.zeros_like(targets))
    per_entry = F.binary_cross_entropy_with_logits(logits, effective_targets, reduction="none")
    weighted = per_entry * mask.float() * weights
    denom = (mask.float() * weights).sum().clamp_min(1.0)
    return weighted.sum() / denom


def effective_support_size(values: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Compute the effective support size (ESS) of nonnegative weights along the last dimension.

    For a vector v (assumed nonnegative), ESS(v) = (||v||_1^2) / (||v||_2^2).
    This is scale-invariant and lies in [1, D] when v has at least one non-zero entry.

    Args:
      values: Tensor [..., D]. Absolute values are used internally.
      eps: Small constant to avoid division-by-zero when v is all zeros.
    Returns:
      Tensor [...] with ESS values.
    """
    v = values.abs()
    l1 = v.sum(dim=-1)
    l2_sq = (v * v).sum(dim=-1)
    return (l1 * l1) / (l2_sq + float(eps))


def unlabeled_sparsity_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_value: float = -1.0,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Penalize high probabilities on unlabeled entries to encourage sparse predictions."""
    mask = targets == ignore_value
    if not mask.any():
        return logits.sum() * 0.0
    probs = torch.sigmoid(logits)
    penalty = torch.relu(probs - float(threshold))
    return penalty[mask].mean()


def unlabeled_pu_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_value: float = -1.0,
    positive_value: float = 1.0,
    prior: float = 0.5,
) -> torch.Tensor:
    """Non-negative PU risk on unlabeled entries using a class-prior correction."""
    unlabeled = targets == ignore_value
    positives = targets == positive_value
    if not unlabeled.any() or not positives.any():
        return logits.sum() * 0.0
    # Logistic loss for negative label: log(1+exp(logit))
    loss_neg = F.softplus(logits)
    risk_u = loss_neg[unlabeled].mean()
    risk_p = loss_neg[positives].mean()
    corrected = risk_u - float(prior) * risk_p
    return torch.clamp(corrected, min=0.0)


def compute_auc_scores(
    probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    names: Optional[Sequence[str]] = None,
    ignore_value: Optional[float] = -1.0,
) -> Optional[Dict[str, Dict[str, float]]]:
    """Compute per-dimension AUROC/AUPRC with sklearn if available (optionally ignoring a mask value)."""
    try:
        import numpy as np  # noqa: WPS433
        from sklearn.metrics import average_precision_score, roc_auc_score  # type: ignore
    except ImportError:  # pragma: no cover
        return None

    p = probs.detach().cpu().numpy()
    t = targets.detach().cpu().numpy()
    if p.ndim == 1:
        p = p.reshape(-1, 1)
        t = t.reshape(-1, 1)

    per_dim: Dict[str, Dict[str, float]] = {}
    for j in range(p.shape[1]):
        tj = t[:, j]
        keep = np.ones_like(tj, dtype=bool)
        if ignore_value is not None:
            keep = tj != ignore_value
        if not np.any(keep):
            continue
        tj = tj[keep]
        pj = p[:, j][keep]
        if np.all(tj == tj[0]):  # skip degenerate columns
            continue
        key = names[j] if names and j < len(names) else str(j)
        try:
            per_dim[str(key)] = {
                "auroc": float(roc_auc_score(tj, pj)),
                "auprc": float(average_precision_score(tj, pj)),
            }
        except ValueError:
            continue
    if not per_dim:
        return None
    macro = {
        "auroc": float(sum(v["auroc"] for v in per_dim.values()) / len(per_dim)),
        "auprc": float(sum(v["auprc"] for v in per_dim.values()) / len(per_dim)),
    }
    return {"per_dimension": per_dim, "macro": macro}


def build_gates_from_regions(
    x: torch.Tensor,
    region_probs: torch.Tensor,
    concept_to_region: Union[torch.Tensor, Sequence[int]],
) -> torch.Tensor:
    """Build per-concept gates from region probabilities and a concept->region map."""
    mapping = concept_to_region
    if not isinstance(mapping, torch.Tensor):
        mapping = torch.tensor(list(mapping), dtype=torch.long, device=x.device)
    else:
        mapping = mapping.to(device=x.device)
    gates = torch.ones_like(x)
    valid_mask = mapping >= 0
    if valid_mask.any():
        gates[:, valid_mask] = region_probs[:, mapping[valid_mask]]
    return gates


def compute_plausibility(
    concept_probs: torch.Tensor,
    region_probs: torch.Tensor,
    concept_to_region: Sequence[int],
    *,
    threshold: float,
    region_names: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Compute implausible activation rates (concept active while gate off)."""
    mapping = torch.tensor(list(concept_to_region), dtype=torch.long, device=concept_probs.device)
    valid_mask = mapping >= 0
    if not valid_mask.any():
        return {}
    gates = build_gates_from_regions(concept_probs, region_probs, mapping)
    active = concept_probs > threshold
    implausible = active & (gates < threshold)
    active_count = int(active.sum().item())
    implaus_count = int(implausible.sum().item())
    per_region: Dict[str, object] = {}
    for r_idx in mapping[valid_mask].unique().tolist():
        r_mask = mapping == int(r_idx)
        if not r_mask.any():
            continue
        region_name = (
            str(region_names[int(r_idx)]) if region_names and int(r_idx) < len(region_names) else str(int(r_idx))
        )
        r_active = int(active[:, r_mask].sum().item())
        r_implaus = int(implausible[:, r_mask].sum().item())
        if r_active > 0:
            per_region[region_name] = {
                "implausible": r_implaus,
                "active": r_active,
                "implausible_rate": r_implaus / max(r_active, 1),
            }
    return {
        "implausible": implaus_count,
        "active": active_count,
        "implausible_rate": implaus_count / max(active_count, 1),
        "per_region": per_region,
    }


def load_region_map(path: Path, num_concepts: int) -> Tuple[List[str], List[int]]:
    """
    Load concept->region mapping from JSON.

    Expected format: {"concept_to_region": {"0": "lung", "1": "heart", ...}}
    Returns (region_names, concept_to_region_index_list).
    """
    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    mapping = payload.get("concept_to_region")
    if mapping is None:
        raise RuntimeError(f"region map must contain 'concept_to_region': {path}")
    regions_raw = payload.get("regions")
    region_names: List[str] = []
    name_to_idx: Dict[str, int] = {}
    if isinstance(regions_raw, list) and regions_raw:
        region_names = [str(r) for r in regions_raw]
        name_to_idx = {name: idx for idx, name in enumerate(region_names)}
    concept_to_region: List[int] = [-1] * num_concepts
    for key, region_name_raw in mapping.items():
        try:
            c_idx = int(key)
        except (TypeError, ValueError):
            continue
        if c_idx < 0 or c_idx >= num_concepts:
            continue
        if isinstance(region_name_raw, int):
            ridx = region_name_raw
        else:
            rname = str(region_name_raw)
            if region_names and rname not in name_to_idx:
                raise RuntimeError(f"Unknown region '{rname}' not present in {path}['regions'].")
            if rname not in name_to_idx:
                name_to_idx[rname] = len(region_names)
                region_names.append(rname)
            ridx = name_to_idx[rname]
        if ridx < 0 or ridx >= len(region_names):
            continue
        concept_to_region[c_idx] = int(ridx)
    return region_names, concept_to_region


def build_region_targets(
    concepts: torch.Tensor,
    concept_to_region: Sequence[int],
    num_regions: int,
    *,
    masked_value: Optional[float] = None,
    default_value: Optional[float] = 0.0,
    include_mask: Optional[Sequence[bool]] = None,
) -> torch.Tensor:
    """Max-pool concept values within each region to derive region targets.

    When masked_value is provided (e.g., -1), entries equal to masked_value are ignored. If a row has no unmasked
    concept in a region, the region target is set to default_value (defaults to masked_value when omitted).
    """
    if num_regions <= 0:
        raise ValueError("num_regions must be positive when building region targets.")
    mapping = torch.tensor(list(concept_to_region), dtype=torch.long, device=concepts.device)
    if include_mask is not None:
        include = torch.tensor(list(include_mask), dtype=torch.bool, device=concepts.device)
        if include.numel() != mapping.numel():
            raise ValueError("include_mask must have the same length as concept_to_region.")
        mapping = mapping.clone()
        mapping[~include] = -1
    if masked_value is None:
        region_targets = torch.full(
            (concepts.shape[0], num_regions),
            float(default_value) if default_value is not None else 0.0,
            dtype=concepts.dtype,
            device=concepts.device,
        )
        for region_idx in range(num_regions):
            mask = mapping == region_idx
            if mask.any():
                region_targets[:, region_idx] = concepts[:, mask].max(dim=1).values
        return region_targets

    fill = masked_value if default_value is None else float(default_value)
    region_targets = torch.full(
        (concepts.shape[0], num_regions),
        float(fill),
        dtype=concepts.dtype,
        device=concepts.device,
    )
    for region_idx in range(num_regions):
        mask = mapping == region_idx
        if not mask.any():
            continue
        vals = concepts[:, mask]
        mentioned = vals != float(masked_value)
        min_val = torch.finfo(vals.dtype).min
        vals_for_max = torch.where(mentioned, vals, torch.full_like(vals, min_val))
        max_vals = vals_for_max.max(dim=1).values
        has_mention = mentioned.any(dim=1)
        region_targets[:, region_idx] = torch.where(
            has_mention,
            max_vals,
            torch.full_like(max_vals, float(fill)),
        )
    return region_targets


class ConceptDataset(Dataset):
    """Dataset wrapper for concept tensors, label tensors, and optional region targets."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, region_targets: Optional[torch.Tensor] = None):
        self.x = x
        self.y = y
        self.region_targets = region_targets

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        if self.region_targets is not None:
            return self.x[idx], self.y[idx], self.region_targets[idx]
        return self.x[idx], self.y[idx]


class CBMHead(nn.Module):
    """Two-layer MLP head for concept-to-label prediction."""

    def __init__(self, input_dim: int, num_labels: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(input_dim, num_labels),
        )

    def forward(
        self,
        x: torch.Tensor,
        region_targets: Optional[torch.Tensor] = None,
        clamp_regions: bool = False,
    ) -> torch.Tensor:
        return self.net(x)


class HierarchicalCBMHead(nn.Module):
    """
    Region→finding hierarchical head with multiplicative gating.

    - Predicts region abnormality scores from the input concept vector.
    - Applies region gates to concept features based on a concept→region map.
    - Feeds gated concepts to a label MLP.
    """

    def __init__(
        self,
        input_dim: int,
        num_labels: int,
        concept_to_region: List[int],
        num_regions: int,
        dropout: float = 0.3,
        gate_floor: float = 0.0,
        gate_temperature: float = 1.0,
    ):
        super().__init__()
        self.register_buffer("concept_to_region", torch.tensor(concept_to_region, dtype=torch.long))
        self.num_regions = num_regions
        self.gate_floor = float(gate_floor)
        self.gate_temperature = float(gate_temperature)
        self.region_head = nn.Linear(input_dim, num_regions)
        # Linear head without hidden layers so labels are linear functions of gated concepts.
        self.label_head = nn.Linear(input_dim, num_labels, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        region_targets: Optional[torch.Tensor] = None,
        clamp_regions: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        region_logits = self.region_head(x)
        temperature = max(self.gate_temperature, 1e-6)
        region_probs = torch.sigmoid(region_logits / temperature)
        if self.gate_floor > 0.0:
            eps = float(min(max(self.gate_floor, 0.0), 1.0))
            region_probs = eps + (1.0 - eps) * region_probs

        if clamp_regions and region_targets is not None:
            # Be robust to callers passing CPU targets while the model is on GPU.
            region_targets = region_targets.to(device=region_probs.device, dtype=region_probs.dtype)
            region_probs = region_probs * region_targets.detach()

        gates = build_gates_from_regions(x, region_probs, self.concept_to_region)
        gated_x = x * gates
        label_logits = self.label_head(gated_x)
        return label_logits, region_logits, region_probs
