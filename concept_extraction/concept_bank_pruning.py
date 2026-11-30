#!/usr/bin/env python3
"""Prune a RadGraph/SapBERT-derived concept bank for CBM training.

This script post-processes:
  - a concept inventory (concept_inventory.json), and
  - per-study concepts (study_concepts.jsonl)

by applying configurable filters (frequency, category, assertions, name regexes),
then writes:
  - a pruned concept inventory,
  - a pruned per-study concepts file,
  - a concept index mapping concepts to integer ids, and optionally
  - a dense label matrix (study x concept) for CBM training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

from sklearn.metrics import mutual_info_score

import yaml

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

# Ensure repository root is on sys.path when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lib.paths import OUTPUTS  # noqa: E402
from lib.constants import UMLS_ROOT  # noqa: E402
from concept_extraction.concepts import aggregation as concept_agg  # noqa: E402


Inventory = Dict[str, Dict[str, Any]]

# Heuristic pattern for concepts that encode overall normality / lack of acute disease.
NORMALITY_PATTERN = re.compile(
    r"(?:\bnormal\b|no acute|no significant|no abnormal|unremarkable)", re.IGNORECASE
)

_CUI_PATTERN = re.compile(r"^C\d+$")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_bank_dir = OUTPUTS / "snomed_mimic_bank"
    default_inventory = default_bank_dir / "concept_inventory.json"
    default_study_concepts = default_bank_dir / "study_concepts.jsonl"
    parser = argparse.ArgumentParser(
        description=(
            "Prune a SapBERT-linked concept bank and per-study concepts to a "
            "smaller, CBM-friendly subset."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--inventory-path",
        type=str,
        default=str(default_inventory),
        help="Path to concept_inventory.json produced by build_concept_bank.py.",
    )
    parser.add_argument(
        "--study-concepts-path",
        type=str,
        default=str(default_study_concepts),
        help="Path to study_concepts.jsonl produced by build_concept_bank.py.",
    )
    parser.add_argument(
        "--meta-path",
        type=str,
        default=None,
        help=(
            "Optional path to concept_bank.meta.json. "
            "If omitted, will look next to --inventory-path."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUTS / "snomed_mimic_bank_pruned"),
        help="Directory where pruned artifacts will be written.",
    )

    # Concept-level filters.
    parser.add_argument(
        "--include-category",
        action="append",
        choices=["finding", "anatomy_scaffold", "device"],
        default=None,
        help=(
            "Concept categories to keep. "
            "If omitted, only 'finding' concepts are retained."
        ),
    )
    parser.add_argument(
        "--min-total-occurrences",
        type=int,
        default=10,
        help="Minimum total instances (all assertions) required to keep a concept.",
    )
    parser.add_argument(
        "--min-present-occurrences",
        type=int,
        default=1,
        help="Minimum number of 'present' instances required to keep a concept.",
    )
    parser.add_argument(
        "--min-present-fraction",
        type=float,
        default=0.0,
        help=(
            "Minimum fraction of 'present' instances over total required to keep a concept. "
            "Set to 0.0 to disable."
        ),
    )
    parser.add_argument(
        "--max-concepts",
        type=int,
        default=None,
        help=(
            "Optional cap on the number of concepts to keep; if set, the top-K concepts "
            "by total frequency (after other filters) are retained."
        ),
    )
    parser.add_argument(
        "--name-include-regex",
        type=str,
        default=None,
        help="Optional regex; only concepts whose canonical_name matches are kept.",
    )
    parser.add_argument(
        "--name-exclude-regex",
        type=str,
        default=None,
        help="Optional regex; concepts whose canonical_name matches are removed.",
    )

    parser.add_argument(
        "--vocab-allow-path",
        type=str,
        default=None,
        help=(
            "Optional JSON/YAML file listing allowed CUIs and/or concept names. "
            "If provided, concepts not present in this allowlist are dropped."
        ),
    )
    parser.add_argument(
        "--vocab-allow-mode",
        type=str,
        choices=["auto", "cui", "name", "both"],
        default="auto",
        help=(
            "How to interpret entries in --vocab-allow-path. "
            "'auto' treats C*-style tokens as CUIs and others as names."
        ),
    )
    parser.add_argument(
        "--drop-normality-concepts",
        action="store_true",
        help=(
            "If set, drop concepts whose canonical_name suggests overall normality or lack "
            "of acute pathology (e.g. 'normal study', 'no acute cardiopulmonary disease')."
        ),
    )
    parser.add_argument(
        "--filter-spec",
        type=str,
        default=None,
        help=(
            "Optional YAML/JSON file defining extra concept filters (drop names/regexes) "
            "and additional normality patterns. Intended to make pruning reproducible."
        ),
    )

    parser.add_argument(
        "--mi-labels-csv", type=str, default=None,
        help="Path to CheXpert labels CSV for MI-based concept filtering.",
    )
    parser.add_argument(
        "--mi-label-columns", nargs="+", default=None,
        help="Label columns to compute MI against (defaults to CheXpert14).",
    )
    parser.add_argument(
        "--mi-top-k", type=int, default=None,
        help="Keep only top-K concepts by maximum MI score across labels.",
    )
    parser.add_argument(
        "--mi-threshold", type=float, default=None,
        help="Minimum MI score threshold for concept retention.",
    )

    # Label matrix options.
    parser.add_argument(
        "--emit-label-matrix",
        action="store_true",
        help=(
            "If set, emit a dense label matrix (labels.npz) with shape "
            "[num_studies, num_concepts] for CBM training."
        ),
    )
    parser.add_argument(
        "--label-mode",
        choices=["binary", "multi_assertion"],
        default="binary",
        help=(
            "Encoding for labels when --emit-label-matrix is set. "
            "'binary' treats selected assertions as positive vs not; "
            "'multi_assertion' encodes absent/uncertain/present as integer codes."
        ),
    )
    parser.add_argument(
        "--label-positive-assertion",
        dest="label_positive_assertions",
        action="append",
        choices=["present", "absent", "uncertain"],
        default=None,
        help=(
            "Assertion values to treat as positive when building the label matrix. "
            "Can be specified multiple times. Defaults to ['present']."
        ),
    )

    parser.add_argument(
        "--normalize-locations",
        action="store_true",
        help=(
            "If set, normalize location strings in per-study concepts to a coarse vocabulary "
            "(e.g. left/right/upper/lower/heart/lungs/pleura/mediastinum). "
            "Labels remain per-concept (location-agnostic)."
        ),
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce stdout logging.",
    )
    return parser.parse_args(argv)


def load_inventory(path: Path) -> Inventory:
    if not path.exists():
        raise SystemExit(f"Concept inventory not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise SystemExit(f"Unexpected inventory format in {path}: expected object at top level.")
    return dict(payload)


def load_vocab_allowlist(path_str: Optional[str], mode: str) -> Tuple[Optional[Set[str]], Optional[Set[str]]]:
    """Load an allowlist of CUIs and/or canonical names from JSON or YAML."""
    if not path_str:
        return None, None
    path = Path(path_str).expanduser()
    if not path.exists():
        raise SystemExit(f"Vocab allowlist file not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            data = yaml.safe_load(text)
        except Exception as exc:
            raise SystemExit(f"Failed to parse vocab allowlist {path}: {exc}") from exc

    allowed_cuis: Set[str] = set()
    allowed_names: Set[str] = set()

    def _is_cui_like(token: str) -> bool:
        return bool(re.fullmatch(r"C\d+", token.strip()))

    def add_token(token: str) -> None:
        token = token.strip()
        if not token:
            return
        is_cui = _is_cui_like(token)
        if mode == "cui":
            if is_cui:
                allowed_cuis.add(token)
            return
        if mode == "name":
            allowed_names.add(token)
            return
        if mode == "both":
            if is_cui:
                allowed_cuis.add(token)
            else:
                allowed_names.add(token)
            return
        # auto
        if is_cui:
            allowed_cuis.add(token)
        else:
            allowed_names.add(token)

    def add_entry(entry: Any) -> None:
        if isinstance(entry, str):
            add_token(entry)
        elif isinstance(entry, Mapping):
            cui = entry.get("cui")
            name = entry.get("name") or entry.get("canonical_name")
            if cui:
                add_token(str(cui))
            if name:
                allowed_names.add(str(name).strip())

    if isinstance(data, list):
        for item in data:
            add_entry(item)
    elif isinstance(data, Mapping):
        for key in ("cui", "cuis", "names", "concepts"):
            value = data.get(key)
            if isinstance(value, list):
                for item in value:
                    add_entry(item)
            elif isinstance(value, str):
                add_entry(value)
    else:
        raise SystemExit(f"Unsupported vocab allowlist format in {path}")

    return (allowed_cuis or None), (allowed_names or None)


def _load_json_or_yaml(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = yaml.safe_load(text)
    if not isinstance(payload, Mapping):
        raise SystemExit(f"Filter spec must be a JSON/YAML object: {path}")
    return dict(payload)


def _compile_regexes(patterns: Sequence[str], *, label: str, path: Path) -> List[re.Pattern[str]]:
    compiled: List[re.Pattern[str]] = []
    for raw in patterns:
        pattern = str(raw)
        if not pattern.strip():
            continue
        try:
            compiled.append(re.compile(pattern))
        except re.error as exc:
            raise SystemExit(f"Invalid {label} regex in {path}: {pattern!r} ({exc})") from exc
    return compiled


def load_filter_spec(path_str: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Load a pruning filter spec and normalize it to simple structures."""
    if not path_str:
        return None, {}
    path = Path(path_str).expanduser()
    if not path.exists():
        raise SystemExit(f"Filter spec file not found: {path}")
    payload = _load_json_or_yaml(path)
    drop_cuis_raw = payload.get("drop_cuis") or []
    if not isinstance(drop_cuis_raw, list):
        raise SystemExit(f"filter-spec drop_cuis must be a list: {path}")
    drop_cuis = {str(x).strip() for x in drop_cuis_raw if str(x).strip()}
    drop_names_raw = payload.get("drop_names") or []
    if not isinstance(drop_names_raw, list):
        raise SystemExit(f"filter-spec drop_names must be a list: {path}")
    drop_names = {str(x).strip() for x in drop_names_raw if str(x).strip()}

    drop_regexes_raw = payload.get("drop_name_regexes") or []
    if not isinstance(drop_regexes_raw, list):
        raise SystemExit(f"filter-spec drop_name_regexes must be a list: {path}")
    drop_regexes = _compile_regexes([str(x) for x in drop_regexes_raw], label="drop_name_regexes", path=path)

    normality_raw = payload.get("normality_regexes") or []
    if not isinstance(normality_raw, list):
        raise SystemExit(f"filter-spec normality_regexes must be a list: {path}")
    normality_regexes = _compile_regexes([str(x) for x in normality_raw], label="normality_regexes", path=path)

    snomed_guard_raw = payload.get("snomed_path_guard") or {}
    if not isinstance(snomed_guard_raw, Mapping):
        raise SystemExit(f"filter-spec snomed_path_guard must be an object: {path}")
    snomed_guard_enabled = bool(snomed_guard_raw.get("enabled", False))
    snomed_guard_sab = str(snomed_guard_raw.get("sab") or "SNOMEDCT_US").strip() or "SNOMEDCT_US"
    snomed_guard_min_depth_raw = snomed_guard_raw.get("min_depth", 0)
    try:
        snomed_guard_min_depth = int(snomed_guard_min_depth_raw or 0)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"filter-spec snomed_path_guard.min_depth must be an int: {path}") from exc
    if snomed_guard_min_depth < 0:
        raise SystemExit(f"filter-spec snomed_path_guard.min_depth must be >= 0: {path}")
    snomed_guard_drop_raw = snomed_guard_raw.get("drop_ancestor_cuis") or []
    if not isinstance(snomed_guard_drop_raw, list):
        raise SystemExit(f"filter-spec snomed_path_guard.drop_ancestor_cuis must be a list: {path}")
    snomed_guard_drop = {str(x).strip() for x in snomed_guard_drop_raw if str(x).strip()}
    snomed_guard_drop = {cui for cui in snomed_guard_drop if _CUI_PATTERN.match(cui)}
    snomed_guard_mrhier = snomed_guard_raw.get("mrhier_path")
    snomed_guard_mrconso = snomed_guard_raw.get("mrconso_path")
    snomed_guard_cfg = {
        "enabled": snomed_guard_enabled,
        "sab": snomed_guard_sab,
        "min_depth": snomed_guard_min_depth,
        "drop_ancestor_cuis": snomed_guard_drop,
        "mrhier_path": str(snomed_guard_mrhier).strip() if snomed_guard_mrhier else None,
        "mrconso_path": str(snomed_guard_mrconso).strip() if snomed_guard_mrconso else None,
    }

    label_guard_raw = payload.get("label_leakage_guard") or {}
    if not isinstance(label_guard_raw, Mapping):
        raise SystemExit(f"filter-spec label_leakage_guard must be an object: {path}")
    label_guard_enabled = bool(label_guard_raw.get("enabled", False))
    label_guard_sab = str(label_guard_raw.get("sab") or "SNOMEDCT_US").strip() or "SNOMEDCT_US"
    label_guard_mrhier = label_guard_raw.get("mrhier_path")
    label_guard_mrconso = label_guard_raw.get("mrconso_path")
    label_defs_raw = label_guard_raw.get("labels") or []
    if label_guard_enabled and not isinstance(label_defs_raw, list):
        raise SystemExit(f"filter-spec label_leakage_guard.labels must be a list: {path}")
    label_defs: List[Dict[str, Any]] = []
    for item in label_defs_raw if isinstance(label_defs_raw, list) else []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        seed_raw = item.get("seed_cuis") or item.get("seed_cui") or []
        if not isinstance(seed_raw, list):
            raise SystemExit(f"filter-spec label_leakage_guard.labels[{name}].seed_cuis must be a list: {path}")
        seed_cuis = {str(x).strip() for x in seed_raw if str(x).strip()}
        seed_cuis = {cui for cui in seed_cuis if _CUI_PATTERN.match(cui)}
        if not seed_cuis:
            continue
        ancestor_depth_raw = item.get("ancestor_depth", 0)
        try:
            ancestor_depth = int(ancestor_depth_raw or 0)
        except (TypeError, ValueError) as exc:
            raise SystemExit(
                f"filter-spec label_leakage_guard.labels[{name}].ancestor_depth must be an int: {path}"
            ) from exc
        if ancestor_depth < 0:
            raise SystemExit(
                f"filter-spec label_leakage_guard.labels[{name}].ancestor_depth must be >= 0: {path}"
            )
        anatomy_regex = item.get("anatomy_regex")
        if anatomy_regex is None:
            anatomy_regex = item.get("ancestor_anatomy_regex")
        if anatomy_regex is not None and not isinstance(anatomy_regex, str):
            raise SystemExit(
                f"filter-spec label_leakage_guard.labels[{name}].anatomy_regex must be a string: {path}"
            )
        label_defs.append(
            {
                "name": name,
                "seed_cuis": sorted(seed_cuis),
                "ancestor_depth": ancestor_depth,
                "anatomy_regex": str(anatomy_regex).strip() if anatomy_regex else None,
            }
        )
    label_guard_cfg = {
        "enabled": label_guard_enabled,
        "sab": label_guard_sab,
        "mrhier_path": str(label_guard_mrhier).strip() if label_guard_mrhier else None,
        "mrconso_path": str(label_guard_mrconso).strip() if label_guard_mrconso else None,
        "labels": label_defs,
    }

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = {
        "path": str(path),
        "name": str(payload.get("name") or path.stem),
        "version": int(payload.get("version") or 1),
        "sha256": sha256,
    }
    normalized = {
        "drop_cuis": drop_cuis,
        "drop_names": drop_names,
        "drop_regexes": drop_regexes,
        "normality_regexes": normality_regexes,
        "label_leakage_guard": label_guard_cfg,
        "snomed_path_guard": snomed_guard_cfg,
        "meta": meta,
    }
    return payload, normalized


def compute_label_leakage_guard_sets(
    *,
    concept_cuis: Set[str],
    label_defs: Sequence[Mapping[str, Any]],
    mrhier_path: Path,
    mrconso_path: Optional[Path],
    sab: str,
    quiet: bool,
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, Optional[re.Pattern[str]]]]:
    """Compute label leakage drops using SNOMED hierarchy.

    Returns:
      - descendant CUIs per label (concept CUI has a PTR that passes through any seed AUI)
      - ancestor CUIs per label (up to ancestor_depth steps from seed CUIs)
      - compiled anatomy regex per label (optional; used to condition drops on triplet anatomy)
    """
    if not label_defs:
        return {}, {}, {}
    if not mrhier_path.exists():
        raise FileNotFoundError(f"MRHIER file not found: {mrhier_path}")

    label_names = [str(item.get("name")) for item in label_defs if str(item.get("name") or "").strip()]
    seed_cuis_by_label: Dict[str, Set[str]] = {}
    ancestor_depth_by_label: Dict[str, int] = {}
    anatomy_regex_by_label: Dict[str, Optional[re.Pattern[str]]] = {}
    for item in label_defs:
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        seeds = {str(x).strip() for x in (item.get("seed_cuis") or []) if str(x).strip()}
        seeds = {cui for cui in seeds if _CUI_PATTERN.match(cui)}
        if not seeds:
            continue
        seed_cuis_by_label[name] = seeds
        ancestor_depth_by_label[name] = int(item.get("ancestor_depth") or 0)
        raw_regex = item.get("anatomy_regex")
        if raw_regex is None:
            raw_regex = item.get("ancestor_anatomy_regex")
        if isinstance(raw_regex, str) and raw_regex.strip():
            try:
                anatomy_regex_by_label[name] = re.compile(raw_regex.strip(), flags=re.IGNORECASE)
            except re.error as exc:
                raise SystemExit(f"Invalid label_leakage_guard anatomy regex for {name}: {raw_regex!r} ({exc})") from exc
        else:
            anatomy_regex_by_label[name] = None

    if not seed_cuis_by_label:
        return {}, {}, {}

    seed_cui_to_labels: Dict[str, List[str]] = {}
    for label, seeds in seed_cuis_by_label.items():
        for cui in seeds:
            seed_cui_to_labels.setdefault(cui, []).append(label)

    needs_ancestors = any(depth > 0 for depth in ancestor_depth_by_label.values())
    needed_auis: Set[str] = set()
    seed_auis_by_label: Dict[str, Set[str]] = {label: set() for label in label_names}
    seed_ptrs_by_label: Dict[str, List[str]] = {label: [] for label in label_names}
    ptrs_by_cui: Dict[str, List[str]] = {}

    start = time.time()
    for fields in _iter_rrf_fields(mrhier_path, max_splits=8):
        if len(fields) < 7:
            continue
        cui = fields[0]
        if fields[4] != sab:
            continue
        aui = fields[1]
        ptr = fields[6]
        if cui in concept_cuis and ptr:
            ptrs_by_cui.setdefault(cui, []).append(ptr)
        labels = seed_cui_to_labels.get(cui)
        if labels:
            for label in labels:
                seed_auis_by_label.setdefault(label, set()).add(aui)
                if ptr:
                    seed_ptrs_by_label.setdefault(label, []).append(ptr)
                    if needs_ancestors and ancestor_depth_by_label.get(label, 0) > 0:
                        for token in ptr.split("."):
                            token = token.strip()
                            if token:
                                needed_auis.add(token)

    if not quiet:
        elapsed = time.time() - start
        print(f"[info] label_leakage_guard: scanned MRHIER (sab={sab}, {elapsed:.1f}s)")
        for label in label_names:
            print(
                f"[info] label_leakage_guard: label={label} seed_cuis={len(seed_cuis_by_label.get(label, []))} "
                f"seed_auis={len(seed_auis_by_label.get(label, set()))} seed_ptrs={len(seed_ptrs_by_label.get(label, []))}"
            )

    aui_to_cui: Dict[str, str] = {}
    if needs_ancestors:
        if mrconso_path is None:
            raise SystemExit("label_leakage_guard requires mrconso_path when any ancestor_depth > 0.")
        if not mrconso_path.exists():
            raise FileNotFoundError(f"MRCONSO file not found: {mrconso_path}")
        start_conso = time.time()
        if needed_auis:
            for fields in _iter_rrf_fields(mrconso_path, max_splits=15):
                if len(fields) < 15:
                    continue
                if fields[11] != sab:
                    continue
                aui = fields[7]
                if aui in needed_auis and aui not in aui_to_cui:
                    aui_to_cui[aui] = fields[0]
                    if len(aui_to_cui) >= len(needed_auis):
                        break
        if not quiet:
            elapsed = time.time() - start_conso
            print(
                f"[info] label_leakage_guard: resolved {len(aui_to_cui)}/{len(needed_auis)} AUIs via MRCONSO "
                f"(sab={sab}, {elapsed:.1f}s)"
            )

    descendant_cuis_by_label: Dict[str, Set[str]] = {label: set() for label in label_names}
    # Always include the seed CUIs themselves as leakage hits. Relying solely on MRHIER PTR
    # membership can miss a seed concept if it lacks a SNOMED hierarchy row (or if PTR is empty),
    # which would allow direct label leakage to slip through.
    for label, seed_cuis in seed_cuis_by_label.items():
        descendant_cuis_by_label.setdefault(label, set()).update(seed_cuis)
    for cui, ptrs in ptrs_by_cui.items():
        for ptr in ptrs:
            tokens = {token for token in (t.strip() for t in ptr.split(".")) if token}
            for label, seed_auis in seed_auis_by_label.items():
                if seed_auis and (tokens & seed_auis):
                    descendant_cuis_by_label.setdefault(label, set()).add(cui)

    ancestor_cuis_by_label: Dict[str, Set[str]] = {label: set() for label in label_names}
    if needs_ancestors and aui_to_cui:
        for label, ptrs in seed_ptrs_by_label.items():
            depth = int(ancestor_depth_by_label.get(label, 0) or 0)
            if depth <= 0:
                continue
            for ptr in ptrs:
                chain: List[str] = []
                for token in (t.strip() for t in ptr.split(".")):
                    ancestor_cui = aui_to_cui.get(token)
                    if not ancestor_cui:
                        continue
                    if not chain or chain[-1] != ancestor_cui:
                        chain.append(ancestor_cui)
                if not chain:
                    continue
                for ancestor in chain[-(depth + 1) :]:
                    ancestor_cuis_by_label.setdefault(label, set()).add(ancestor)

    if not quiet:
        total_desc = sum(len(v) for v in descendant_cuis_by_label.values())
        total_anc = sum(len(v) for v in ancestor_cuis_by_label.values())
        print(f"[info] label_leakage_guard: descendant_hits={total_desc} ancestor_hits={total_anc}")

    return descendant_cuis_by_label, ancestor_cuis_by_label, anatomy_regex_by_label


def _resolve_umls_rrf_path(override: Optional[str], filename: str) -> Path:
    if override:
        path = Path(override).expanduser()
        if path.is_dir():
            path = path / filename
        return path
    if UMLS_ROOT:
        return Path(UMLS_ROOT).expanduser() / filename
    return Path(filename)


def _iter_rrf_fields(path: Path, *, max_splits: int) -> Iterable[List[str]]:
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                continue
            yield line.split("|", max_splits)


def compute_snomed_path_guard_hits(
    *,
    concept_cuis: Set[str],
    banned_ancestor_cuis: Set[str],
    mrhier_path: Path,
    mrconso_path: Path,
    sab: str,
    quiet: bool,
) -> Tuple[Dict[str, Set[str]], Dict[str, int]]:
    """Return (CUI -> banned ancestor hits), (CUI -> max SNOMED path depth)."""
    if not concept_cuis:
        return {}, {}
    if not mrhier_path.exists():
        raise FileNotFoundError(f"MRHIER file not found: {mrhier_path}")
    if not mrconso_path.exists():
        raise FileNotFoundError(f"MRCONSO file not found: {mrconso_path}")

    start = time.time()
    ptr_by_cui: Dict[str, List[str]] = {}
    needed_auis: Set[str] = set()

    for fields in _iter_rrf_fields(mrhier_path, max_splits=8):
        if len(fields) < 7:
            continue
        cui = fields[0]
        if cui not in concept_cuis:
            continue
        if fields[4] != sab:
            continue
        ptr = fields[6]
        if ptr:
            ptr_by_cui.setdefault(cui, []).append(ptr)
            for token in ptr.split("."):
                token = token.strip()
                if token:
                    needed_auis.add(token)

    if not quiet:
        elapsed = time.time() - start
        print(
            f"[info] snomed_path_guard: collected {len(ptr_by_cui)} CUIs and {len(needed_auis)} AUIs from MRHIER "
            f"(sab={sab}, {elapsed:.1f}s)"
        )

    aui_to_cui: Dict[str, str] = {}
    if needed_auis:
        start_conso = time.time()
        for fields in _iter_rrf_fields(mrconso_path, max_splits=15):
            if len(fields) < 15:
                continue
            if fields[11] != sab:
                continue
            aui = fields[7]
            if aui in needed_auis and aui not in aui_to_cui:
                aui_to_cui[aui] = fields[0]
                if len(aui_to_cui) >= len(needed_auis):
                    break
        if not quiet:
            elapsed = time.time() - start_conso
            print(
                f"[info] snomed_path_guard: resolved {len(aui_to_cui)}/{len(needed_auis)} AUIs via MRCONSO "
                f"(sab={sab}, {elapsed:.1f}s)"
            )

    hits: Dict[str, Set[str]] = {}
    depths: Dict[str, int] = {}
    for cui, ptrs in ptr_by_cui.items():
        matched: Set[str] = set()
        if cui in banned_ancestor_cuis:
            matched.add(cui)
        max_depth = 0
        for ptr in ptrs:
            depth = 0
            for token in ptr.split("."):
                ancestor_cui = aui_to_cui.get(token)
                if ancestor_cui and ancestor_cui in banned_ancestor_cuis:
                    matched.add(ancestor_cui)
                if ancestor_cui:
                    depth += 1
            if depth > max_depth:
                max_depth = depth
        if matched:
            hits[cui] = matched
        depths[cui] = max_depth

    if not quiet:
        print(f"[info] snomed_path_guard: flagged {len(hits)}/{len(ptr_by_cui)} concepts for removal")
    for cui in concept_cuis:
        depths.setdefault(cui, 0)
    return hits, depths


def compute_concept_label_mi(
    study_concepts_path: Path,
    labels_csv_path: Path,
    pruned_concept_names: Sequence[str],
    label_columns: Sequence[str],
    study_id_column: str = "study_id",
    quiet: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Compute MI(concept, label) for label-aware concept filtering."""
    import pandas as pd
    from lib.ids import normalize_id as normalize_generic_id

    def normalize_study_id(value: object) -> Optional[str]:
        text = normalize_generic_id(value)
        if not text:
            return None
        match = re.search(r"(\d+)$", str(text))
        if match:
            return match.group(1).lstrip("0") or "0"
        return str(text).lstrip("0") or "0"

    # Load CheXpert labels
    labels_df = pd.read_csv(labels_csv_path)
    label_lookup: Dict[str, Dict[str, int]] = {}
    for _, row in labels_df.iterrows():
        sid = normalize_study_id(row.get(study_id_column))
        if sid is None or sid in label_lookup:
            continue
        label_lookup[sid] = {
            col: 1 if float(row.get(col, 0)) > 0 else 0
            for col in label_columns
        }
    
    # Build concept presence vectors from study_concepts.jsonl
    concept_set = set(pruned_concept_names)
    study_concepts = {}  # {study_id: {concept_name: present}}
    
    with study_concepts_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            sid_raw = record.get("study_id", "")
            sid = normalize_study_id(sid_raw)
            if sid is None or sid not in label_lookup:
                continue
            present = set()
            for c in record.get("concepts", []):
                cname = c.get("concept")
                if cname in concept_set:
                    assertion = (c.get("assertion") or "").lower()
                    if assertion == "present":
                        present.add(cname)
            study_concepts[sid] = present
    
    # Align studies
    aligned_sids = sorted(set(study_concepts.keys()) & set(label_lookup.keys()))
    if not quiet:
        print(f"[info] MI computation: {len(aligned_sids)} aligned studies")
    
    # Compute MI for each (concept, label) pair
    mi_scores = {}
    for cname in pruned_concept_names:
        c_vec = [1 if cname in study_concepts.get(sid, set()) else 0 
                 for sid in aligned_sids]
        mi_scores[cname] = {}
        for lcol in label_columns:
            l_vec = [label_lookup[sid].get(lcol, 0) for sid in aligned_sids]
            mi_scores[cname][lcol] = mutual_info_score(c_vec, l_vec)
    
    return mi_scores


def apply_mi_filter(
    inventory: Inventory,
    mi_scores: Dict[str, Dict[str, float]],
    top_k: Optional[int],
    threshold: Optional[float],
    quiet: bool = False,
) -> Inventory:
    """Filter concepts by MI scores (max across labels)."""
    max_mi = {name: max(scores.values()) for name, scores in mi_scores.items()}
    
    filtered = dict(inventory)
    
    if threshold is not None:
        filtered = {n: e for n, e in filtered.items() if max_mi.get(n, 0) >= threshold}
        if not quiet:
            print(f"[info] MI threshold {threshold}: {len(inventory)} -> {len(filtered)}")
    
    if top_k is not None and len(filtered) > top_k:
        ranked = sorted(filtered.keys(), key=lambda n: -max_mi.get(n, 0))
        keep = set(ranked[:top_k])
        filtered = {n: e for n, e in filtered.items() if n in keep}
        if not quiet:
            print(f"[info] MI top-{top_k}: kept {len(filtered)} concepts")
    
    return filtered


def compile_regex(pattern: Optional[str]) -> Optional[re.Pattern[str]]:
    if not pattern:
        return None
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise SystemExit(f"Invalid regex pattern {pattern!r}: {exc}") from exc


def filter_inventory(
    inventory: Inventory,
    args: argparse.Namespace,
    allowed_cuis: Optional[Set[str]],
    allowed_names: Optional[Set[str]],
) -> Tuple[Inventory, Dict[str, Any]]:
    include_categories = set(args.include_category or ["finding"])
    name_include_pattern = compile_regex(args.name_include_regex)
    name_exclude_pattern = compile_regex(args.name_exclude_regex)
    _spec_payload, spec = load_filter_spec(args.filter_spec)
    drop_cuis: Set[str] = spec.get("drop_cuis", set()) if spec else set()
    drop_names: Set[str] = spec.get("drop_names", set()) if spec else set()
    drop_regexes: List[re.Pattern[str]] = spec.get("drop_regexes", []) if spec else []
    normality_regexes: List[re.Pattern[str]] = spec.get("normality_regexes", []) if spec else []
    label_guard_cfg: Dict[str, Any] = spec.get("label_leakage_guard", {}) if spec else {}
    label_guard_enabled = bool(label_guard_cfg.get("enabled", False))
    label_guard_sab = str(label_guard_cfg.get("sab") or "SNOMEDCT_US").strip() or "SNOMEDCT_US"
    snomed_guard_cfg: Dict[str, Any] = spec.get("snomed_path_guard", {}) if spec else {}
    snomed_guard_enabled = bool(snomed_guard_cfg.get("enabled", False))
    snomed_guard_drop: Set[str] = set(snomed_guard_cfg.get("drop_ancestor_cuis", set()) or set())
    snomed_guard_sab = str(snomed_guard_cfg.get("sab") or "SNOMEDCT_US").strip() or "SNOMEDCT_US"
    snomed_guard_min_depth = int(snomed_guard_cfg.get("min_depth") or 0)
    snomed_guard_hits: Dict[str, Set[str]] = {}
    snomed_depths: Dict[str, int] = {}
    label_descendants: Dict[str, Set[str]] = {}
    label_ancestors: Dict[str, Set[str]] = {}
    label_ancestor_regex: Dict[str, Optional[re.Pattern[str]]] = {}

    concept_cuis = {str(entry.get("cui")).strip() for entry in inventory.values() if entry.get("cui")}

    if snomed_guard_enabled and (snomed_guard_drop or snomed_guard_min_depth > 0):
        mrhier_path = _resolve_umls_rrf_path(snomed_guard_cfg.get("mrhier_path"), "MRHIER.RRF")
        mrconso_path = _resolve_umls_rrf_path(snomed_guard_cfg.get("mrconso_path"), "MRCONSO.RRF")
        snomed_guard_hits, snomed_depths = compute_snomed_path_guard_hits(
            concept_cuis=concept_cuis,
            banned_ancestor_cuis=snomed_guard_drop,
            mrhier_path=mrhier_path,
            mrconso_path=mrconso_path,
            sab=snomed_guard_sab,
            quiet=args.quiet,
        )

    if label_guard_enabled:
        mrhier_path = _resolve_umls_rrf_path(label_guard_cfg.get("mrhier_path"), "MRHIER.RRF")
        mrconso_path = _resolve_umls_rrf_path(label_guard_cfg.get("mrconso_path"), "MRCONSO.RRF")
        label_defs = label_guard_cfg.get("labels") or []
        label_descendants, label_ancestors, label_ancestor_regex = compute_label_leakage_guard_sets(
            concept_cuis=concept_cuis,
            label_defs=label_defs,
            mrhier_path=mrhier_path,
            mrconso_path=mrconso_path,
            sab=label_guard_sab,
            quiet=args.quiet,
        )

    report: Dict[str, Any] = {
        "input_concepts": len(inventory),
        "kept_concepts": 0,
        "dropped": {},
        "filter_spec": spec.get("meta") if spec else None,
        "top_dropped_by_spec": [],
    }
    if label_guard_enabled and (label_descendants or label_ancestors):
        label_summary: Dict[str, Any] = {}
        for label in sorted(set(label_descendants.keys()) | set(label_ancestors.keys())):
            label_summary[label] = {
                "descendant_cuis": len(label_descendants.get(label, set())),
                "ancestor_cuis": len(label_ancestors.get(label, set())),
            }
        report["label_leakage_guard"] = {
            "enabled": True,
            "sab": label_guard_sab,
            "labels": label_summary,
        }
    dropped_counts: MutableMapping[str, int] = {}
    dropped_by_spec: List[Tuple[int, str, str]] = []

    def _drop(reason: str, total: int, name: str) -> None:
        dropped_counts[reason] = int(dropped_counts.get(reason, 0)) + 1
        if reason.startswith("spec:"):
            dropped_by_spec.append((int(total), str(name), reason))

    pruned_inventory: Inventory = {}
    for canonical_name, entry in inventory.items():
        category = entry.get("category")
        if category not in include_categories:
            _drop("category", 0, canonical_name)
            continue
        stats = entry.get("stats", {}) or {}
        total_count = int(stats.get("total", 0))
        assertion_counts = stats.get("by_assertion", {}) or {}
        present_count = int(assertion_counts.get("present", 0))

        if total_count < int(args.min_total_occurrences):
            _drop("min_total_occurrences", total_count, canonical_name)
            continue
        if present_count < int(args.min_present_occurrences):
            _drop("min_present_occurrences", total_count, canonical_name)
            continue
        if args.min_present_fraction > 0.0:
            if total_count == 0:
                _drop("min_present_fraction", total_count, canonical_name)
                continue
            present_fraction = present_count / float(total_count)
            if present_fraction < float(args.min_present_fraction):
                _drop("min_present_fraction", total_count, canonical_name)
                continue

        if name_include_pattern is not None and not name_include_pattern.search(canonical_name):
            _drop("name_include_regex", total_count, canonical_name)
            continue
        if name_exclude_pattern is not None and name_exclude_pattern.search(canonical_name):
            _drop("name_exclude_regex", total_count, canonical_name)
            continue

        if args.drop_normality_concepts:
            if NORMALITY_PATTERN.search(canonical_name):
                _drop("normality_builtin", total_count, canonical_name)
                continue
            if any(p.search(canonical_name) for p in normality_regexes):
                _drop("spec:normality", total_count, canonical_name)
                continue

        if canonical_name in drop_names:
            _drop("spec:drop_name", total_count, canonical_name)
            continue
        cui = entry.get("cui")
        if cui:
            leak_reason: Optional[str] = None
            anatomy: Optional[str] = None
            if "@" in canonical_name:
                anatomy = canonical_name.split("@", 1)[1].strip().lower()

            for label, hits in label_descendants.items():
                if str(cui) not in hits:
                    continue
                rx = label_ancestor_regex.get(label)
                if rx is None:
                    leak_reason = f"spec:label_leakage_guard:{label}:descendant"
                    break
                if anatomy is not None and rx.search(anatomy):
                    leak_reason = f"spec:label_leakage_guard:{label}:descendant"
                    break

            if leak_reason is None and anatomy is not None:
                for label, hits in label_ancestors.items():
                    if str(cui) not in hits:
                        continue
                    rx = label_ancestor_regex.get(label)
                    if rx and rx.search(anatomy):
                        leak_reason = f"spec:label_leakage_guard:{label}:ancestor"
                        break
            if leak_reason:
                _drop(leak_reason, total_count, canonical_name)
                continue
        if snomed_guard_min_depth > 0 and cui:
            depth = int(snomed_depths.get(str(cui), 0) or 0)
            if depth > 0 and depth < snomed_guard_min_depth:
                _drop("spec:snomed_min_depth", total_count, canonical_name)
                continue
        if drop_cuis and cui in drop_cuis:
            _drop("spec:drop_cui", total_count, canonical_name)
            continue
        if snomed_guard_hits and cui in snomed_guard_hits:
            _drop("spec:snomed_path_guard", total_count, canonical_name)
            continue
        if any(p.search(canonical_name) for p in drop_regexes):
            _drop("spec:drop_regex", total_count, canonical_name)
            continue

        if allowed_cuis or allowed_names:
            if allowed_cuis and cui not in allowed_cuis:
                _drop("vocab_allowlist_cui", total_count, canonical_name)
                continue
            if allowed_names and canonical_name not in allowed_names:
                _drop("vocab_allowlist_name", total_count, canonical_name)
                continue

        pruned_inventory[canonical_name] = entry

    if args.max_concepts is not None and len(pruned_inventory) > int(args.max_concepts):
        # Keep the top-K concepts by total count after all other filters.
        sorted_names = sorted(
            pruned_inventory.keys(),
            key=lambda name: (-int(pruned_inventory[name].get("stats", {}).get("total", 0)), name),
        )
        keep_count = int(args.max_concepts)
        keep_names = set(sorted_names[:keep_count])
        pruned_inventory = {name: pruned_inventory[name] for name in sorted_names if name in keep_names}

    report["kept_concepts"] = len(pruned_inventory)
    report["dropped"] = {k: int(v) for k, v in sorted(dropped_counts.items(), key=lambda kv: (-kv[1], kv[0]))}
    if dropped_by_spec:
        dropped_by_spec.sort(key=lambda t: (-t[0], t[1]))
        report["top_dropped_by_spec"] = [
            {"total": int(total), "name": name, "reason": reason} for total, name, reason in dropped_by_spec[:60]
        ]
    return pruned_inventory, report


def build_concept_index(pruned_inventory: Inventory) -> Tuple[List[str], Dict[str, int], Dict[str, Any]]:
    """Build ordered concept list, name->index mapping, and index payload."""
    sorted_names: List[str] = sorted(
        pruned_inventory.keys(),
        key=lambda name: (-int(pruned_inventory[name].get("stats", {}).get("total", 0)), name),
    )
    name_to_index: Dict[str, int] = {name: index for index, name in enumerate(sorted_names)}
    concept_records: List[Dict[str, Any]] = []
    for index, name in enumerate(sorted_names):
        entry = pruned_inventory[name]
        concept_records.append(
            {
                "index": index,
                "name": name,
                "cui": entry.get("cui"),
                "category": entry.get("category"),
                "semantic_type": entry.get("semantic_type"),
                "stats": entry.get("stats"),
            }
        )
    index_payload: Dict[str, Any] = {"concepts": concept_records}
    return sorted_names, name_to_index, index_payload


def load_source_meta(meta_path: Path) -> Tuple[Optional[str], Optional[str]]:
    if not meta_path.exists():
        return None, None
    with meta_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        return None, None
    radgraph_version = payload.get("radgraph_version")  # type: ignore[assignment]
    linker_model = payload.get("linker_model")  # type: ignore[assignment]
    return radgraph_version, linker_model


def normalize_location_value(raw: Optional[str]) -> Optional[str]:
    """Normalize free-form location text to a coarse vocabulary."""
    if not raw:
        return None
    text = raw.lower()

    laterality = None
    if "bilateral" in text:
        laterality = "bilateral"
    elif "right" in text:
        laterality = "right"
    elif "left" in text:
        laterality = "left"

    region = None
    if any(token in text for token in ("apex", "apical", "upper")):
        region = "upper"
    elif any(token in text for token in ("base", "basilar", "lower")):
        region = "lower"

    structure = None
    if any(token in text for token in ("cardiac", "heart")):
        structure = "heart"
    elif any(token in text for token in ("lung", "pulmonary")):
        structure = "lungs"
    elif "pleural" in text:
        structure = "pleura"
    elif "mediastin" in text:
        structure = "mediastinum"
    elif any(token in text for token in ("hilar", "hilum")):
        structure = "hilum"
    elif any(token in text for token in ("abdomen", "abdominal")):
        structure = "abdomen"

    parts = [part for part in (laterality, region, structure) if part]
    if not parts:
        stripped = text.strip()
        return stripped or None
    return " ".join(parts)


def prune_study_concepts(
    source_path: Path,
    destination_path: Path,
    name_to_index: Mapping[str, int],
    positive_assertions: Sequence[str],
    emit_label_matrix: bool,
    label_mode: str,
    normalize_locations: bool,
    quiet: bool,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Stream through study_concepts.jsonl, filter to pruned concepts, and optionally build labels."""
    positive_set = {value.lower() for value in positive_assertions}

    study_ids: List[str] = []
    row_positive_indices: List[List[int]] = []
    row_state_maps: List[Dict[int, str]] = []

    studies_kept = 0

    destination_tmp = destination_path
    try:
        if source_path.resolve(strict=False) == destination_path.resolve(strict=False):
            destination_tmp = destination_path.with_name(destination_path.name + ".tmp")
            if not quiet:
                print(f"[warn] destination equals source; writing pruned study concepts to temp file: {destination_tmp}")
    except Exception:
        # If resolve fails for any reason, fall back to writing directly.
        destination_tmp = destination_path

    with source_path.open("r", encoding="utf-8") as source_handle, destination_tmp.open(
        "w", encoding="utf-8"
    ) as dest_handle:
        for raw_line in source_handle:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            concepts = record.get("concepts") or []
            filtered_concepts: List[Dict[str, Any]] = []
            positive_indices_for_study: List[int] = []
            state_for_study: Dict[int, str] = {}

            for concept_entry in concepts:
                concept_name = concept_entry.get("concept")
                if concept_name not in name_to_index:
                    continue
                if normalize_locations:
                    concept_entry["location"] = normalize_location_value(concept_entry.get("location"))
                filtered_concepts.append(concept_entry)
                assertion_value = (concept_entry.get("assertion") or "").lower()
                concept_index = name_to_index[concept_name]
                if emit_label_matrix:
                    if label_mode == "binary":
                        if assertion_value in positive_set:
                            positive_indices_for_study.append(concept_index)
                    else:
                        if assertion_value in concept_agg.ASSERTION_ALLOWED:
                            prev = state_for_study.get(concept_index)
                            prev_score = concept_agg.ASSERTION_PRECEDENCE.get(prev, -1) if prev else -1
                            curr_score = concept_agg.ASSERTION_PRECEDENCE.get(assertion_value, -1)
                            if curr_score > prev_score:
                                state_for_study[concept_index] = assertion_value

            if not filtered_concepts:
                continue

            record["concepts"] = filtered_concepts
            dest_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            studies_kept += 1

            if emit_label_matrix:
                study_ids.append(str(record.get("study_id")))
                if label_mode == "binary":
                    # Deduplicate indices while preserving deterministic order.
                    if positive_indices_for_study:
                        dedup_indices = sorted(set(positive_indices_for_study))
                    else:
                        dedup_indices = []
                    row_positive_indices.append(dedup_indices)
                else:
                    row_state_maps.append(state_for_study)

    if destination_tmp != destination_path:
        destination_tmp.replace(destination_path)

    label_payload: Optional[Dict[str, Any]] = None
    if emit_label_matrix:
        if np is None:
            raise SystemExit(
                "numpy is required to emit the label matrix but is not installed. "
                "Install it or rerun without --emit-label-matrix."
            )
        num_studies = len(study_ids)
        num_concepts = len(name_to_index)
        if not quiet:
            print(f"[info] building dense label matrix of shape ({num_studies}, {num_concepts})")
        if label_mode == "binary":
            labels = np.zeros((num_studies, num_concepts), dtype=bool)
            for study_index, indices in enumerate(row_positive_indices):
                if indices:
                    labels[study_index, indices] = True
        else:
            # Integer codes: 0=none, 1=absent, 2=uncertain, 3=present.
            labels = np.zeros((num_studies, num_concepts), dtype=np.int8)
            for study_index, state_map in enumerate(row_state_maps):
                for concept_index, assertion_value in state_map.items():
                    code = 0
                    if assertion_value == "absent":
                        code = 1
                    elif assertion_value == "uncertain":
                        code = 2
                    elif assertion_value == "present":
                        code = 3
                    if code:
                        labels[study_index, concept_index] = code
        label_payload = {
            "labels": labels,
            "study_ids": study_ids,
        }

    return studies_kept, label_payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    if args.label_positive_assertions:
        positive_assertions = [value.lower() for value in args.label_positive_assertions]
    else:
        positive_assertions = ["present"]

    inventory_path = Path(args.inventory_path).expanduser()
    study_concepts_path = Path(args.study_concepts_path).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    allowed_cuis: Optional[Set[str]]
    allowed_names: Optional[Set[str]]
    allowed_cuis, allowed_names = load_vocab_allowlist(args.vocab_allow_path, args.vocab_allow_mode)

    if not args.quiet:
        print(f"[info] loading concept inventory from {inventory_path}")
    inventory = load_inventory(inventory_path)
    pruned_inventory, filter_report = filter_inventory(inventory, args, allowed_cuis, allowed_names)

    # === MI-BASED FILTERING ===
    if args.mi_labels_csv:
        from lib.labels import CHEXPERT_LABELS  # reuse standard labels
        mi_label_cols = args.mi_label_columns or list(CHEXPERT_LABELS)
        
        mi_scores = compute_concept_label_mi(
            study_concepts_path=study_concepts_path,
            labels_csv_path=Path(args.mi_labels_csv).expanduser(),
            pruned_concept_names=list(pruned_inventory.keys()),
            label_columns=mi_label_cols,
            quiet=args.quiet,
        )
        pruned_inventory = apply_mi_filter(
            pruned_inventory, mi_scores,
            top_k=args.mi_top_k,
            threshold=args.mi_threshold,
            quiet=args.quiet,
        )
    # === END MI FILTERING ===

    if not pruned_inventory:
        raise SystemExit("No concepts remained after pruning; adjust your thresholds and try again.")

    sorted_names, name_to_index, index_payload = build_concept_index(pruned_inventory)

    meta_path = Path(args.meta_path).expanduser() if args.meta_path else inventory_path.with_name(
        "concept_bank.meta.json"
    )
    radgraph_version, linker_model = load_source_meta(meta_path)
    concept_count = len(pruned_inventory)
    instance_count = sum(int(entry.get("stats", {}).get("total", 0)) for entry in pruned_inventory.values())
    meta_payload = concept_agg.build_meta_payload(
        concept_count=concept_count,
        instance_count=instance_count,
        radgraph_version=radgraph_version,
        linker_model=linker_model,
    )
    if filter_report.get("filter_spec"):
        meta_payload["filter_spec"] = filter_report["filter_spec"]

    inventory_out_path = output_dir / "concept_inventory.pruned.json"
    meta_out_path = output_dir / "concept_bank.pruned.meta.json"
    index_out_path = output_dir / "concept_index.json"
    study_out_path = output_dir / "study_concepts.pruned.jsonl"
    report_out_path = output_dir / "concept_pruning_report.json"
    filter_spec_out_path: Optional[Path] = None
    if args.filter_spec:
        filter_spec_out_path = output_dir / "concept_filter_spec.yml"
        filter_spec_out_path.write_text(
            Path(args.filter_spec).expanduser().read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    if not args.quiet:
        print(f"[info] writing pruned concept inventory with {concept_count} concepts to {inventory_out_path}")
    with inventory_out_path.open("w", encoding="utf-8") as handle:
        json.dump(pruned_inventory, handle, ensure_ascii=False, indent=2)

    with meta_out_path.open("w", encoding="utf-8") as handle:
        json.dump(meta_payload, handle, ensure_ascii=False, indent=2)

    with index_out_path.open("w", encoding="utf-8") as handle:
        json.dump(index_payload, handle, ensure_ascii=False, indent=2)

    if not study_concepts_path.exists():
        raise SystemExit(f"Study concepts file not found: {study_concepts_path}")
    if not args.quiet:
        print(f"[info] pruning per-study concepts from {study_concepts_path}")
    emit_label_matrix = bool(args.emit_label_matrix)
    studies_kept, label_payload = prune_study_concepts(
        study_concepts_path,
        study_out_path,
        name_to_index,
        positive_assertions=positive_assertions,
        emit_label_matrix=emit_label_matrix,
        label_mode=args.label_mode,
        normalize_locations=args.normalize_locations,
        quiet=args.quiet,
    )

    if emit_label_matrix and label_payload is not None:
        if np is None:
            raise SystemExit(
                "numpy is required to emit the label matrix but is not installed. "
                "Install it or rerun without --emit-label-matrix."
            )
        labels = label_payload["labels"]
        study_ids = np.array(label_payload["study_ids"])
        concept_names = np.array(sorted_names)
        cuis = np.array([pruned_inventory[name].get("cui") for name in sorted_names])
        labels_out_path = output_dir / "labels.npz"
        if not args.quiet:
            print(f"[info] writing label matrix to {labels_out_path}")
        extra = {"label_mode": np.array(args.label_mode)}
        if args.label_mode == "multi_assertion":
            extra["assertion_codes"] = np.array(["none", "absent", "uncertain", "present"])
        np.savez_compressed(
            labels_out_path,
            labels=labels,
            study_ids=study_ids,
            concept_names=concept_names,
            cuis=cuis,
            **extra,
        )
    with report_out_path.open("w", encoding="utf-8") as handle:
        json.dump(filter_report, handle, ensure_ascii=False, indent=2)

    if not args.quiet:
        print(f"[done] pruned concept inventory   : {inventory_out_path}")
        print(f"[done] pruned concept meta       : {meta_out_path}")
        print(f"[done] concept index             : {index_out_path}")
        print(f"[done] pruned per-study concepts : {study_out_path}")
        if filter_spec_out_path is not None:
            print(f"[done] filter spec snapshot      : {filter_spec_out_path}")
        print(f"[done] pruning report           : {report_out_path}")
        print(f"[info] studies with at least one pruned concept: {studies_kept}")


if __name__ == "__main__":
    main(sys.argv[1:])
