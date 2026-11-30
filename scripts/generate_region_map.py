#!/usr/bin/env python3
"""Generate a concept->region map JSON for the pruned concept bank."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

from lib.constants import OUTPUTS_ROOT


STY_TO_REGION = {
    "Finding": "lung",  # default for findings without explicit location
    "Body Location or Region": "mediastinum",
    "Body Part, Organ, or Organ Component": "mediastinum",
    "Body Structure": "mediastinum",
    "Sign or Symptom": "lung",
    "Anatomical Structure": "mediastinum",
    "Spatial Concept": None,
}

LOC_TO_REGION = {
    "pleur": "pleura",
    "lung": "lung",
    "pulmon": "lung",
    "hemithorax": "pleura",
    "cardiac": "heart",
    "heart": "heart",
    "mediastin": "mediastinum",
    "aorta": "mediastinum",
    "rib": "bone",
    "osseous": "bone",
    "bone": "bone",
    "spine": "bone",
}

REGION_ORDER = ["lung", "pleura", "heart", "mediastinum", "bone", "other"]


def load_bank(bank_dir: Path) -> Tuple[list, dict]:
    index_path = bank_dir / "concept_index.json"
    inv_path = bank_dir / "concept_inventory.pruned.json"
    if not index_path.exists() or not inv_path.exists():
        raise SystemExit("concept index or inventory missing in " + str(bank_dir))
    index_data = json.loads(index_path.read_text())
    concepts = index_data["concepts"] if isinstance(index_data, dict) else index_data
    inv = json.loads(inv_path.read_text())
    return concepts, inv


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate concept_to_region map from pruned concept bank.")
    parser.add_argument(
        "--bank-dir",
        type=Path,
        default=OUTPUTS_ROOT / "snomed_mimic_bank_pruned",
        help="Directory containing concept_index.json and concept_inventory.pruned.json.",
    )
    args = parser.parse_args()

    concepts, inv = load_bank(args.bank_dir)
    concept_to_region: Dict[str, str] = {}
    region_counts: Dict[str, int] = defaultdict(int)

    for rec in concepts:
        idx = rec["index"] if isinstance(rec, dict) else rec.get("index")
        name = rec["name"] if isinstance(rec, dict) else rec.get("name")
        entry = inv.get(name, {})
        region = None

        # 1) locations_supported
        for loc in entry.get("locations_supported") or []:
            l = loc.lower()
            for token, region_name in LOC_TO_REGION.items():
                if token in l:
                    region = region_name
                    break
            if region:
                break

        # 2) semantic_type fallback
        if region is None:
            sty = entry.get("semantic_type") or ""
            region = STY_TO_REGION.get(sty, None)

        # 3) default
        if region is None:
            region = "other"

        concept_to_region[str(idx)] = region
        region_counts[region] += 1

    payload = {
        "concept_to_region": concept_to_region,
        "regions": REGION_ORDER,
        "counts": region_counts,
    }
    out_path = args.bank_dir / "region_map.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[done] wrote {out_path}")
    print("[info] region counts:", dict(region_counts))


if __name__ == "__main__":
    main()
