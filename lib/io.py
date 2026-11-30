"""Small I/O helpers shared across scripts."""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch


def open_text(path: Path):
    """Open a plain text or .gz file in text mode."""
    path = path.expanduser()
    if path.suffix.lower() == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def load_tensor(
    path: Path,
    *,
    map_location: Union[str, torch.device] = "cpu",
    npz_keys: Sequence[str] = ("arr_0", "probs", "targets", "labels"),
) -> torch.Tensor:
    """Load a tensor from .pt/.pth/.npy/.npz."""
    path = path.expanduser()
    suffix = path.suffix.lower()

    if suffix in {".pt", ".pth"}:
        obj = torch.load(path, map_location=map_location)
        return obj if isinstance(obj, torch.Tensor) else torch.tensor(obj)

    if suffix == ".npy":
        return torch.tensor(np.load(path))

    if suffix == ".npz":
        npz = np.load(path)
        if not isinstance(npz, np.lib.npyio.NpzFile):
            return torch.tensor(npz)
        for key in npz_keys:
            if key in npz:
                return torch.tensor(npz[key])
        if len(npz.files) == 1:
            return torch.tensor(npz[npz.files[0]])
        raise RuntimeError(f"NPZ {path} missing expected keys ({', '.join(npz_keys)}).")

    raise ValueError(f"Unsupported tensor format: {path}")

