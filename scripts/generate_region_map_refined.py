#!/usr/bin/env python3
"""Generate a refined concept->region map with weighted rules + audit.

The original region mapping used a "first match wins" heuristic over
`locations_supported`, which can yield noisy assignments because the location
list often contains multiple regions (e.g., pleural effusion mentions "lung"
early in the list, despite being pleural).

This script assigns each concept to a single region using a scored heuristic
over:
  - `locations_supported`
  - concept name + aliases
  - semantic type (weak fallback)
and supports a small set of explicit overrides for known ambiguous concepts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.constants import OUTPUTS_ROOT

REGION_ORDER = ["lung", "pleura", "heart", "mediastinum", "bone", "other"]
REGEX_FLAGS = re.IGNORECASE

# Curated semantic type allowlist to region
STY_TO_REGION = {
    # Pulmonary/pleural
    "Thoracic Site": "lung",
    "Respiratory System": "lung",
    "Pulmonary Vessels": "lung",
    # Cardiac/mediastinal
    "Cardiovascular System": "heart",
    "Heart": "heart",
    "Great Vessel": "mediastinum",
    "Mediastinum": "mediastinum",
    # Skeletal
    "Bone": "bone",
    "Vertebral Body": "bone",
}

SOURCE_WEIGHTS: Dict[str, float] = {
    # concept name is the cleanest signal
    "name": 2.0,
    # aliases are helpful but can be noisy
    "alias": 1.25,
    # locations_supported is a mixed bag; use but don't let it dominate
    "loc": 1.0,
    # semantic type is a weak fallback
    "sty": 0.5,
}

# Break ties by favoring more specific regions over broad ones.
TIEBREAK_ORDER = ["heart", "mediastinum", "pleura", "bone", "lung", "other"]
TIEBREAK_SCORE = {name: (len(TIEBREAK_ORDER) - idx) for idx, name in enumerate(TIEBREAK_ORDER)}


@dataclass(frozen=True)
class PatternSpec:
    regex: re.Pattern[str]
    region: str
    weight: float
    label: str
    sources: Optional[Tuple[str, ...]] = None


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, REGEX_FLAGS)


GENERIC_OTHER_NAME_PATTERNS: List[re.Pattern[str]] = [
    _compile(r"\bpatient condition\b"),
    _compile(r"\b(?:unchanged|stabl\w*|stabiliz\w*|improv\w*|worsen\w*|no change)\b"),
    _compile(r"\b(?:increas\w*|decreas\w*|increasing|decreasing)\b"),
    _compile(r"\b(?:mild|moderate|severe|minimal|marked|borderline)\b"),
    _compile(r"\b(?:very )?(?:large|small)\b"),
    _compile(r"\b(?:worse|better)\b"),
    _compile(r"\bpost[- ]?operative\b"),
    _compile(r"\bobscur\w*\b"),
    _compile(r"\bfinding(s)?\b"),
    _compile(r"\bresult\b"),
    _compile(r"\b(?:examin\w*|evaluat\w*|assess\w*)\b"),
    _compile(r"\bindeterminate\b|\bunknown\b"),
    _compile(r"\bqualifier value\b|\bseverity\b"),
    _compile(r"\b(?:laboratory|lab)\b"),
    _compile(r"\bnormality\b|\bnormal\b"),
    _compile(r"\bchange made\b"),
]


# Regex patterns on location/name -> region (word boundaries, case-insensitive).
PATTERNS: List[PatternSpec] = [
    PatternSpec(_compile(r"pneumothorax"), "pleura", 3.0, "pneumothorax"),
    PatternSpec(_compile(r"pleur"), "pleura", 3.0, "pleur*"),
    PatternSpec(_compile(r"\bhemithorax\b"), "pleura", 1.25, "hemithorax"),
    PatternSpec(_compile(r"\batelectas\w*"), "lung", 3.0, "atelectas*"),
    PatternSpec(_compile(r"\bopac\w*"), "lung", 2.5, "opac*"),
    PatternSpec(_compile(r"\blung(s)?\b"), "lung", 3.0, "lung"),
    PatternSpec(_compile(r"\bpulmon\w*"), "lung", 2.5, "pulmon*"),
    PatternSpec(_compile(r"\bbronch\w*"), "lung", 1.25, "bronch*"),
    PatternSpec(_compile(r"\bheart\b"), "heart", 3.0, "heart"),
    PatternSpec(_compile(r"\bcardiac\b"), "heart", 2.5, "cardiac"),
    PatternSpec(
        _compile(r"pericard(?:ial|ium|itis)"),
        "heart",
        3.5,
        "pericard*",
        sources=("name", "alias"),
    ),
    # "cardio*" matches "cardiomediastinal" and "cardiovascular"; keep weaker than heart/lung.
    PatternSpec(_compile(r"\bcardio\w*"), "heart", 1.0, "cardio*"),
    PatternSpec(_compile(r"pneumomediastin"), "mediastinum", 3.0, "pneumomediastin*"),
    PatternSpec(_compile(r"mediastin"), "mediastinum", 3.0, "mediastin*"),
    PatternSpec(_compile(r"\baorta\b"), "mediastinum", 1.5, "aorta"),
    PatternSpec(_compile(r"\bhil(a|ar|um)\w*"), "mediastinum", 2.0, "hilar*"),
    PatternSpec(_compile(r"\bfractur\w*"), "bone", 1.5, "fractur*", sources=("name", "alias")),
    PatternSpec(
        _compile(r"\brib(s)?\b|\bosseous\b|\bvertebra\w*\b|\bspine\b|\bbone\b|\bstern\w*|\bclavic\w*|\bscapul\w*|\bhumer\w*"),
        "bone",
        2.25,
        "bone_terms",
    ),
]

# Small explicit overrides for high-frequency / paper-critical ambiguous concepts.
BUILTIN_OVERRIDES: Dict[str, str] = {
    "Pleural effusion NOS (disorder)": "pleura",
    "Pulmonary (intended site)": "lung",
    "Cardiomegaly NOS": "heart",
}


def load_bank(bank_dir: Path) -> Tuple[List[dict], dict]:
    index_path = bank_dir / "concept_index.json"
    inv_path = bank_dir / "concept_inventory.pruned.json"
    if not index_path.exists() or not inv_path.exists():
        raise SystemExit("concept index or inventory missing in " + str(bank_dir))
    index_data = json.loads(index_path.read_text())
    concepts = index_data["concepts"] if isinstance(index_data, dict) else index_data
    inv = json.loads(inv_path.read_text())
    return concepts, inv


def _iter_aliases(entry: dict) -> Iterable[str]:
    aliases = entry.get("aliases") or []
    if isinstance(aliases, list):
        for alias in aliases:
            if alias:
                yield str(alias)
        return
    if isinstance(aliases, str):
        if aliases.strip():
            yield aliases.strip()


def _add_scores(
    scores: DefaultDict[str, float],
    evidence: List[dict],
    seen: Set[Tuple[str, str]],
    *,
    text: str,
    source: str,
    limit: Optional[int] = None,
) -> None:
    if limit is not None and len(evidence) >= limit:
        return
    if not text:
        return
    weight_mult = float(SOURCE_WEIGHTS.get(source, 1.0))
    for spec in PATTERNS:
        if spec.sources is not None and source not in spec.sources:
            continue
        if spec.regex.search(text):
            key = (spec.region, spec.label)
            if key in seen:
                continue
            seen.add(key)
            delta = float(spec.weight) * weight_mult
            scores[spec.region] += delta
            evidence.append(
                {
                    "source": source,
                    "text": text,
                    "region": spec.region,
                    "pattern": spec.label,
                    "delta": round(delta, 4),
                }
            )
            if limit is not None and len(evidence) >= limit:
                return


def infer_region(name: str, entry: dict, overrides: Dict[str, str], audit_max_evidence: int) -> Tuple[str, dict]:
    """Return (region, audit_details)."""
    if name in overrides:
        region = overrides[name]
        if region not in REGION_ORDER:
            raise RuntimeError(f"Override region must be one of {REGION_ORDER}: {name} -> {region}")
        return region, {"decision": "override", "override": region}

    scores: DefaultDict[str, float] = defaultdict(float)
    evidence: List[dict] = []
    seen_by_source: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)

    # Name + aliases (stronger signals)
    _add_scores(
        scores,
        evidence,
        seen_by_source["name"],
        text=name or "",
        source="name",
        limit=audit_max_evidence * 4,
    )
    for alias in _iter_aliases(entry):
        _add_scores(
            scores,
            evidence,
            seen_by_source["alias"],
            text=alias,
            source="alias",
            limit=audit_max_evidence * 4,
        )

    has_primary_signal = bool(seen_by_source["name"] or seen_by_source["alias"])
    if not has_primary_signal:
        for pat in GENERIC_OTHER_NAME_PATTERNS:
            if pat.search(name or ""):
                return "other", {"decision": "generic_other", "matched": pat.pattern}

    # locations_supported (weaker but plentiful)
    for loc in entry.get("locations_supported") or []:
        _add_scores(
            scores,
            evidence,
            seen_by_source["loc"],
            text=str(loc),
            source="loc",
            limit=audit_max_evidence * 4,
        )

    # semantic type (weak fallback)
    sty = (entry.get("semantic_type") or "").strip()
    sty_region = STY_TO_REGION.get(sty)
    if sty_region:
        scores[sty_region] += SOURCE_WEIGHTS["sty"]
        evidence.append({"source": "sty", "text": sty, "region": sty_region, "pattern": f"sty:{sty}", "delta": SOURCE_WEIGHTS["sty"]})

    best_region = "other"
    best_score = 0.0
    for region_name in REGION_ORDER:
        score = float(scores.get(region_name, 0.0))
        if score > best_score:
            best_region = region_name
            best_score = score
            continue
        if score == best_score and score > 0.0:
            # tie-breaker
            if TIEBREAK_SCORE.get(region_name, 0) > TIEBREAK_SCORE.get(best_region, 0):
                best_region = region_name

    if best_score <= 0.0:
        best_region = "other"

    evidence_sorted = sorted(evidence, key=lambda r: float(r.get("delta", 0.0)), reverse=True)[:audit_max_evidence]
    audit = {
        "decision": "scored",
        "best_score": round(best_score, 4),
        "scores": {r: round(float(scores.get(r, 0.0)), 4) for r in REGION_ORDER},
        "evidence": evidence_sorted,
    }
    return best_region, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate refined concept_to_region map with audit.")
    parser.add_argument(
        "--bank-dir",
        type=Path,
        default=OUTPUTS_ROOT / "snomed_mimic_bank_pruned",
        help="Directory containing concept_index.json and concept_inventory.pruned.json.",
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=None,
        help="Optional JSON file mapping concept name -> region (overrides built-ins).",
    )
    parser.add_argument(
        "--audit-max-evidence",
        type=int,
        default=12,
        help="Max evidence entries per concept in the audit file.",
    )
    args = parser.parse_args()

    concepts, inv = load_bank(args.bank_dir)
    overrides = dict(BUILTIN_OVERRIDES)
    if args.overrides is not None:
        override_payload = json.loads(args.overrides.expanduser().read_text(encoding="utf-8"))
        if not isinstance(override_payload, dict):
            raise SystemExit("--overrides must be a JSON object mapping concept name -> region.")
        overrides.update({str(k): str(v) for k, v in override_payload.items()})
    concept_to_region: Dict[str, str] = {}
    region_counts: Dict[str, int] = defaultdict(int)
    audit: List[dict] = []

    for rec in concepts:
        idx = rec["index"] if isinstance(rec, dict) else rec.get("index")
        name = rec["name"] if isinstance(rec, dict) else rec.get("name")
        entry = inv.get(name, {})
        region, details = infer_region(name or "", entry, overrides=overrides, audit_max_evidence=int(args.audit_max_evidence))
        concept_to_region[str(idx)] = region
        region_counts[region] += 1
        audit.append({"index": idx, "name": name, "region": region, **details})

    payload = {
        "concept_to_region": concept_to_region,
        "regions": REGION_ORDER,
        "counts": region_counts,
    }
    out_path = args.bank_dir / "region_map_refined.json"
    out_path.write_text(json.dumps(payload, indent=2))

    audit_path = args.bank_dir / "region_map_refined.audit.json"
    audit_path.write_text(json.dumps(audit, indent=2))

    print(f"[done] wrote {out_path}")
    print(f"[info] audit log: {audit_path}")
    print("[info] region counts:", dict(region_counts))


if __name__ == "__main__":
    main()
