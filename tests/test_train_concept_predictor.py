from pathlib import Path

import numpy as np

from training.train_concept_predictor import build_examples


def test_build_examples_uses_normalized_id_for_manifest_lookup(tmp_path: Path):
    img_path = tmp_path / "img.jpg"
    img_path.write_bytes(b"x")

    manifest = {"123": img_path}
    labels = np.zeros((1, 2), dtype=np.float32)
    study_ids = ["mimic_cxr:study123"]

    def normalize(value: str) -> str:
        prefix = "mimic_cxr:study"
        return value[len(prefix) :] if value.startswith(prefix) else value

    examples, num_concepts = build_examples(labels, study_ids, manifest, allowed_ids={"123"}, normalize_id=normalize)
    assert num_concepts == 2
    assert len(examples) == 1
    assert examples[0].study_id == "mimic_cxr:study123"
    assert examples[0].path == img_path

