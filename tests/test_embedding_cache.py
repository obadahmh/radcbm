from __future__ import annotations

import time
from pathlib import Path

import torch

from training.train_concept_predictor import _ensure_medclip_feature_cache


def test_existing_cache_is_reused_on_mismatch(tmp_path: Path):
    cache_path = tmp_path / "cache.pt"
    payload = {
        "features": torch.zeros((2, 3)),
        "study_ids": ["a", "b"],
        "manifest_hash": "not-the-current-hash",
        "variant": "vit",
        "processor": {},
        "normalized": True,
    }
    torch.save(payload, cache_path)

    # Mismatching manifest (different hash + row count).
    manifest = {"x": tmp_path / "x.jpg"}

    before = cache_path.stat().st_mtime
    time.sleep(0.01)  # avoid filesystem timestamp resolution edge cases
    out = _ensure_medclip_feature_cache(
        cache_path,
        manifest,
        batch_size=1,
        device=torch.device("cpu"),
        variant="vit",
    )
    after = cache_path.stat().st_mtime

    assert out["study_ids"] == ["a", "b"]
    assert after == before

