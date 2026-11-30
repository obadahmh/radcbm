# RadCBM

A concept bottleneck model for chest X-rays. The concepts are taken from
radiology reports, so no one has to label images by hand.

## How it works

Reports are parsed with RadGraph and the extracted findings are linked to UMLS
with SapBERT. Each study ends up with a list of `finding@anatomy` concepts, each
marked present, absent or uncertain. Rare, non-visual and label-leaking concepts
are pruned, and the rest are grouped by region: lung, heart, pleura,
mediastinum, bone, other.

Two models are then trained. The first predicts the concepts from frozen MedCLIP
image features. The second is a linear layer that predicts CheXpert labels from
those concept scores, with each concept scaled by a gate for its region. Because
the last layer is linear, a prediction can be read off as a sum of concept
contributions, and a concept can be edited to see how the prediction changes.

## Setup

```bash
pip install -r requirements.txt
cp cfg/paths.example.yml cfg/paths.yml   # then fill in your paths
```

Concept extraction also needs a UMLS release, RadGraph, SapBERT and faiss.
Training needs the `medclip` package, with its weights under `pretrained/`.

## Running

The steps, in order. Each script has `--help`.

1. `concept_extraction/build_concept_bank.py` extracts concepts from reports.
2. `concept_extraction/concept_bank_pruning.py` prunes them and writes `labels.npz`.
3. `scripts/generate_region_map_refined.py` assigns each concept to a region.
4. `scripts/build_mimic_chexpert_manifests.py` (or the CheXpert Plus one) writes the image and label CSVs.
5. `scripts/cache_medclip_embeddings.py` caches image features.
6. `scripts/run_radcbm_pipeline.py` trains both models:

```bash
python scripts/run_radcbm_pipeline.py \
  --dataset mimic_cxr \
  --bank-dir outputs/bank_pruned \
  --labels-csv labels.csv \
  --split-csv split.csv \
  --image-features features.pt --freeze-backbone \
  --no-clamp-gates
```

`scripts/run_interventions_cbm.py` runs the concept-editing evaluation.

## Notes

- Keep `--no-clamp-gates`. Without it the region gates are multiplied by targets
  taken from each study's own report, at test time too, so the predictions are
  no longer image-only.
- `scripts/generate_region_map.py` and `scripts/tune_thresholds.py` need
  `PYTHONPATH=.` when run directly.
- `pytest` runs the tests. They use small synthetic inputs and need no data.
