"""Shared label sets (kept lightweight to avoid heavyweight imports in preprocessing scripts)."""
from __future__ import annotations

from typing import Tuple

# Default CheXpert 14 labels.
CHEXPERT_LABELS: Tuple[str, ...] = (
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
)

