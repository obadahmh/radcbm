import json
from pathlib import Path

from concept_extraction import concept_bank_pruning as pruning


def test_prune_study_concepts_in_place(tmp_path: Path) -> None:
    path = tmp_path / "study_concepts.pruned.jsonl"
    rows = [
        {"study_id": "1", "concepts": [{"concept": "Foo", "assertion": "present"}]},
        {"study_id": "2", "concepts": [{"concept": "Foo", "assertion": "absent"}]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    studies_kept, label_payload = pruning.prune_study_concepts(
        source_path=path,
        destination_path=path,
        name_to_index={"Foo": 0},
        positive_assertions=["present"],
        emit_label_matrix=True,
        label_mode="multi_assertion",
        normalize_locations=False,
        quiet=True,
    )

    assert studies_kept == 2
    assert label_payload is not None
    assert label_payload["study_ids"] == ["1", "2"]
    assert label_payload["labels"].shape == (2, 1)

    # In-place pruning should not truncate the file.
    assert path.read_text(encoding="utf-8").strip() != ""

