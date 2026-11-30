import argparse
from pathlib import Path

import scripts.run_radcbm_pipeline as pipeline


def test_pipeline_forwards_image_features(tmp_path: Path, monkeypatch):
    captured = {}

    def fake_main(argv):
        captured["argv"] = list(argv)
        out_dir = Path(argv[argv.index("--output-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_path = Path(argv[argv.index("--emit-predictions") + 1])
        pred_path.write_text("", encoding="utf-8")

    monkeypatch.setattr(pipeline.train_concept_predictor, "main", fake_main)

    args = argparse.Namespace(
        backbone="medclip_vit",
        image_size=320,
        batch_size=2,
        epochs=1,
        lr=1e-4,
        dropout=0.1,
        threshold=0.5,
        concept_predictions=None,
        concept_unmentioned="ignore",
        concept_uncertain="ignore",
        concept_uncertain_weight=0.5,
        graph_reg_weight=0.0,
        graph_reg_source="none",
        graph_reg_edges=None,
        freeze_backbone=True,
        image_features=tmp_path / "features.pt",
        region_loss_weight=1.0,
        no_clamp_gates=False,
        gate_floor=0.1,
        gate_temperature=1.0,
        study_id_strip_prefix=None,
        split_csv=tmp_path / "splits.csv",
        split_column="split",
        concept_split_target="train",
    )
    args.split_csv.write_text("study_id,split\n1,train\n2,val\n", encoding="utf-8")

    labels_npz = tmp_path / "labels.npz"
    labels_npz.write_bytes(b"x")
    images_csv = tmp_path / "images.csv"
    images_csv.write_text("study_id,image_path\n1,a.jpg\n", encoding="utf-8")

    output_root = tmp_path / "pipeline"
    output_root.mkdir(parents=True, exist_ok=True)

    pipeline.run_concept_stage(args, labels_npz, images_csv, region_map=None, output_root=output_root)
    assert "--image-features" in captured["argv"]
    assert str(args.image_features) in captured["argv"]
