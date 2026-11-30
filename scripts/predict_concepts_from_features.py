#!/usr/bin/env python3
"""Emit concept predictions JSONL from precomputed image embeddings.

This is intended for concept predictors trained with `training/train_concept_predictor.py --image-features`
(i.e., feature-based predictors). It supports:
  - Feature tensors aligned with an images CSV row-order (torch.Tensor [N,D])
  - Feature caches stored as {"features": Tensor [N,D], "study_ids": [..]}.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.cbm import HierarchicalCBMHead  # noqa: E402
from lib.data import set_seed  # noqa: E402
from training.train_concept_predictor import build_feature_head  # noqa: E402


def _load_rows(path: Path, *, study_id_column: str, image_path_column: Optional[str]) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuntimeError(f"No header found in {path}")
        if study_id_column not in reader.fieldnames:
            raise RuntimeError(f"{path} missing required column: {study_id_column}")
        if image_path_column and image_path_column not in reader.fieldnames:
            raise RuntimeError(f"{path} missing required column: {image_path_column}")
        return list(reader)


def _load_features(path: Path) -> Tuple[torch.Tensor, Optional[List[str]]]:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "features" in payload and "study_ids" in payload:
        features = payload["features"]
        study_ids = payload["study_ids"]
        if not isinstance(features, torch.Tensor):
            raise RuntimeError("Feature cache 'features' must be a torch.Tensor.")
        if not isinstance(study_ids, list):
            raise RuntimeError("Feature cache 'study_ids' must be a list.")
        return features.to(dtype=torch.float32, copy=False), [str(x) for x in study_ids]
    if isinstance(payload, torch.Tensor):
        return payload.to(dtype=torch.float32, copy=False), None
    raise RuntimeError("Unsupported features payload; expected torch.Tensor or {'features','study_ids'} dict.")


def _build_feature_model(
    state: Dict[str, torch.Tensor],
    *,
    gate_floor: float,
    gate_temperature: float,
) -> torch.nn.Module:
    if "feature_head.0.weight" not in state:
        raise RuntimeError(
            "Checkpoint does not look like a feature-based concept predictor "
            "(missing 'feature_head.0.weight')."
        )
    feature_dim = int(state["feature_head.0.weight"].shape[0])
    num_concepts = int(state["feature_head.3.weight"].shape[0])
    feature_head = build_feature_head(feature_dim, num_concepts, dropout=0.0)

    if any(key.startswith("head.region_head.") for key in state):
        num_regions = int(state["head.region_head.weight"].shape[0])
        dummy_map = [0] * num_concepts
        head = HierarchicalCBMHead(
            input_dim=num_concepts,
            num_labels=num_concepts,
            concept_to_region=dummy_map,
            num_regions=num_regions,
            gate_floor=float(gate_floor),
            gate_temperature=float(gate_temperature),
        )

        class Wrapped(torch.nn.Module):
            def __init__(self, feature_head, head):
                super().__init__()
                self.feature_head = feature_head
                self.head = head

            def forward(self, x: torch.Tensor):
                feats = self.feature_head(x)
                return self.head(feats, region_targets=None, clamp_regions=False)

        model = Wrapped(feature_head, head)
    else:
        model = feature_head

    model.load_state_dict(state, strict=True)
    return model


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Emit concept predictions JSONL from precomputed embeddings.")
    parser.add_argument("--images-csv", type=Path, required=True, help="CSV with at least a study_id column.")
    parser.add_argument("--features-pt", type=Path, required=True, help="Torch tensor cache or dict cache of embeddings.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Feature-based concept predictor checkpoint (best_model.pt).")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path.")
    parser.add_argument("--study-id-column", default="study_id")
    parser.add_argument("--image-path-column", default=None, help="Optional image path column; unused (only validated).")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--gate-floor", type=float, default=0.1)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional cap on number of rows to process (0=all).")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    rows = _load_rows(args.images_csv.expanduser(), study_id_column=args.study_id_column, image_path_column=args.image_path_column)
    if args.max_rows and args.max_rows > 0:
        rows = rows[: int(args.max_rows)]

    features, feat_ids = _load_features(args.features_pt.expanduser())
    if feat_ids is None:
        if int(features.shape[0]) != len(rows):
            raise RuntimeError(
                f"features rows ({int(features.shape[0])}) != images_csv rows ({len(rows)}); "
                "provide a dict cache with study_ids or a features tensor aligned to the CSV order."
            )
        selected = features
        study_ids = [str(r[args.study_id_column]).strip() for r in rows]
    else:
        # Align CSV rows to feature rows by study_id.
        index = {sid: idx for idx, sid in enumerate(feat_ids)}
        selected_rows = []
        study_ids = []
        for r in rows:
            sid = str(r[args.study_id_column]).strip()
            idx = index.get(sid)
            if idx is None:
                continue
            selected_rows.append(int(idx))
            study_ids.append(sid)
        if not selected_rows:
            raise RuntimeError("No overlapping study IDs between --images-csv and --features-pt cache.")
        selected = features[torch.tensor(selected_rows, dtype=torch.long)]

    state = torch.load(args.checkpoint.expanduser(), map_location="cpu")
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    if not isinstance(state, dict):
        raise RuntimeError("Unsupported checkpoint format; expected a state_dict (dict).")

    model = _build_feature_model(state, gate_floor=args.gate_floor, gate_temperature=args.gate_temperature)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    out_path = args.out.expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bs = max(int(args.batch_size), 1)
    with out_path.open("w", encoding="utf-8") as handle, torch.no_grad():
        for start in range(0, int(selected.shape[0]), bs):
            batch = selected[start : start + bs].to(device)
            outputs = model(batch)
            region_probs = None
            if isinstance(outputs, tuple):
                concept_logits = outputs[0]
                region_probs = outputs[2] if len(outputs) > 2 else None
            else:
                concept_logits = outputs
            probs = torch.sigmoid(concept_logits).detach().cpu()
            region_probs_cpu = region_probs.detach().cpu() if isinstance(region_probs, torch.Tensor) else None
            for i in range(probs.shape[0]):
                rec = {"study_id": study_ids[start + i], "probs": probs[i].tolist()}
                if region_probs_cpu is not None:
                    rec["region_probs"] = region_probs_cpu[i].tolist()
                handle.write(json.dumps(rec) + "\n")
    print(f"[done] wrote {out_path} ({len(study_ids)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

