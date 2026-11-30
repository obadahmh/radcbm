#!/usr/bin/env python3
"""Inspect gate plausibility and concept interventions for a trained CBM head."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.constants import RESULTS_ROOT
from lib.cbm import (
    CBMHead,
    HierarchicalCBMHead,
    compute_plausibility,
    load_predictions,
    load_region_map,
)

def load_preds(path: Path) -> Tuple[List[str], torch.Tensor]:
    ids, tensor = load_predictions(path, concept_names=None)
    return ids, tensor


def implausible_stats(
    x: torch.Tensor, region_probs: torch.Tensor, concept_to_region: Sequence[int], threshold: float
) -> Dict[str, float]:
    if not any(int(r) >= 0 for r in concept_to_region):
        active = x > threshold
        active_count = int(active.sum().item())
        return {"implausible": 0, "active": active_count, "implausible_rate": 0.0}

    payload = compute_plausibility(x, region_probs, concept_to_region, threshold=threshold)
    return {
        "implausible": int(payload.get("implausible", 0)),
        "active": int(payload.get("active", 0)),
        "implausible_rate": float(payload.get("implausible_rate", 0.0)),
    }


def intervention_sweep(
    model: torch.nn.Module,
    x: torch.Tensor,
    top_indices: List[int],
    threshold: float,
) -> Dict[str, object]:
    base_logits = model(x)
    if isinstance(base_logits, tuple):
        base_logits = base_logits[0]
    base_probs = torch.sigmoid(base_logits)
    summary: Dict[str, object] = {}
    deltas: List[Dict[str, object]] = []
    for idx in top_indices:
        x_zero = x.clone()
        x_zero[:, idx] = 0.0
        out_zero = model(x_zero)
        if isinstance(out_zero, tuple):
            out_zero = out_zero[0]
        prob_zero = torch.sigmoid(out_zero)

        x_one = x.clone()
        x_one[:, idx] = 1.0
        out_one = model(x_one)
        if isinstance(out_one, tuple):
            out_one = out_one[0]
        prob_one = torch.sigmoid(out_one)

        delta_neg = (prob_zero - base_probs).mean(dim=0)
        delta_pos = (prob_one - base_probs).mean(dim=0)
        deltas.append(
            {
                "concept_index": int(idx),
                "mean_delta_off": delta_neg.tolist(),
                "mean_delta_on": delta_pos.tolist(),
            }
        )
    summary["interventions"] = deltas
    summary["threshold"] = threshold
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run gate plausibility and interventions on a trained CBM head.")
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL of concept predictions (study_id, probs).")
    parser.add_argument("--cbm-checkpoint", type=Path, required=True, help="Trained CBM checkpoint (best_model.pt).")
    parser.add_argument("--region-map", type=Path, default=None, help="Optional region map JSON to build hierarchical head.")
    parser.add_argument("--top-k-concepts", type=int, default=5, help="Top-K concepts by weight magnitude for interventions.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for plausibility.")
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_ROOT / "interventions" / "summary.json",
        help="Output JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ids, x = load_preds(args.predictions)
    device = torch.device("cpu")

    concept_to_region: Optional[List[int]] = None
    region_names: Optional[List[str]] = None
    if args.region_map:
        region_names, concept_to_region = load_region_map(args.region_map, x.shape[1])

    if concept_to_region is not None:
        num_regions = len(region_names) if region_names else 0
        model = HierarchicalCBMHead(x.shape[1], 1, concept_to_region=concept_to_region, num_regions=num_regions)
    else:
        model = CBMHead(x.shape[1], 1, dropout=0.0)
    state = torch.load(args.cbm_checkpoint, map_location=device)
    state_dict = state.get("model", state) if isinstance(state, dict) else state
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()

    x_device = x.to(device)
    outputs = model(x_device)
    region_probs = None
    if isinstance(outputs, tuple) and len(outputs) > 1:
        region_logits = outputs[1]
        region_probs = torch.sigmoid(region_logits).detach().cpu()

    summary: Dict[str, object] = {"num_samples": len(x)}
    if region_probs is not None and concept_to_region is not None:
        summary["plausibility"] = implausible_stats(x, region_probs, concept_to_region, args.threshold)

    # Compute top-K concepts by weight magnitude (label head)
    weight = getattr(model, "label_head", None)
    if weight is not None and hasattr(weight, "weight"):
        importance = weight.weight.detach().abs().sum(dim=0)
        top_k = min(args.top_k_concepts, importance.numel())
        top_vals, top_idx = torch.topk(importance, k=top_k)
        summary["top_concepts_by_weight"] = [
            {"index": int(i), "weight_sum": float(v)} for i, v in zip(top_idx, top_vals)
        ]
        summary["interventions"] = intervention_sweep(model, x_device, top_idx.tolist(), args.threshold)
    else:
        summary["top_concepts_by_weight"] = None
        summary["interventions"] = None

    args.output.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.output.expanduser().write_text(json.dumps(summary, indent=2))
    print(f"[done] wrote {args.output}")


if __name__ == "__main__":
    main()
