from __future__ import annotations

import math

from concept_extraction.concept_bank_pruning import compute_concept_label_mi


def test_compute_concept_label_mi_normalizes_mimic_ids(tmp_path) -> None:
    study_concepts = tmp_path / "study_concepts.jsonl"
    study_concepts.write_text(
        "\n".join(
            [
                '{"study_id":"mimic_cxr:study0001","concepts":[{"concept":"Pleural effusion, NOS","assertion":"present"}]}',
                '{"study_id":"mimic_cxr:study2","concepts":[{"concept":"Pleural effusion, NOS","assertion":"absent"}]}',
                "",
            ]
        ),
        encoding="utf-8",
    )
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text("study_id,Atelectasis\n1,1\n2,0\n", encoding="utf-8")

    scores = compute_concept_label_mi(
        study_concepts_path=study_concepts,
        labels_csv_path=labels_csv,
        pruned_concept_names=["Pleural effusion, NOS"],
        label_columns=["Atelectasis"],
        study_id_column="study_id",
        quiet=True,
    )
    assert "Pleural effusion, NOS" in scores
    mi = scores["Pleural effusion, NOS"]["Atelectasis"]
    assert isinstance(mi, float)
    assert math.isfinite(mi)
    assert mi > 0.0

