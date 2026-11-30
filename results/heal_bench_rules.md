# Heal bench: agent repairs on the real data (policy `rules`)

Seed 42. Clean test macro-F1 0.9498. Each fault is injected, the agent repairs train/val (rolling back any repair that makes val worse), and the initial and final versions are scored once on the locked clean test split. Recovery = share of the lost test F1 won back; shown only when the fault cost ≥ 0.005 F1 (smaller losses are seed noise).

| Scenario | Test F1 broken | Test F1 after | Δ | Recovery | Repairs kept | Tried, rolled back | Stop |
|---|---|---|---|---|---|---|---|
| clean | 0.9498 | 0.9498 | +0.0000 | — | — | — | HEALTHY |
| F1 label noise 20% | 0.9327 | 0.9348 | +0.0021 | 12% | RELABEL_OR_DROP_NOISY | — | HEALTHY |
| F2 corrupt images 25% | 0.9517 | 0.9509 | -0.0008 | — | DROP_CORRUPT_IMAGES, MODALITY_DROPOUT_TRAINING | — | HEALTHY |
| F3 missing text 40% | 0.9504 | 0.9516 | +0.0012 | — | MODALITY_DROPOUT_TRAINING | — | HEALTHY |
| F3 missing image 30% | 0.9484 | 0.9460 | -0.0024 | — | MODALITY_DROPOUT_TRAINING | — | HEALTHY |
| F4 3 classes at 5% | 0.9385 | 0.9473 | +0.0089 | 78% | CLASS_WEIGHTS | — | HEALTHY |
| F5 val->train leak 10% | 0.9519 | 0.9516 | -0.0003 | — | DEDUPLICATE | — | HEALTHY |
| F6 drop 90% of women (train) | 0.9281 | 0.9314 | +0.0033 | 15% | IMPORTANCE_REWEIGHT, RESAMPLE_TRAIN_ONLY | CLASS_WEIGHTS | HEALTHY |
| F6 colour cast 30% (train) | 0.9512 | 0.9488 | -0.0024 | — | IMPORTANCE_REWEIGHT | — | HEALTHY |
| F7 column renamed | crash | 0.9498 | — | restored | REPAIR_SCHEMA | — | HEALTHY |
| F7 year as text | 0.9495 | 0.9495 | +0.0000 | — | REPAIR_SCHEMA | — | HEALTHY |
| F7 usage all null | 0.9409 | 0.9432 | +0.0023 | 26% | REPAIR_SCHEMA | — | HEALTHY |
| F8 leaked usage codes | 0.9263 | 0.9432 | +0.0170 | 72% | DROP_FEATURE, REPAIR_SCHEMA | — | HEALTHY |
| F8 watermark 6 classes | 0.9371 | 0.9465 | +0.0094 | 74% | DROP_FEATURE | — | HEALTHY |

## What the agent changed

- **F1 label noise 20%**: relabelled 3198 train rows (out-of-fold confidence >= 0.60); dropped 1107 low-confidence suspects
- **F2 corrupt images 25%**: removed the image of 5281 train rows (corrupted); they train on text and tabular only; train the fusion MLP with modality dropout 0.25
- **F3 missing text 40%**: train the fusion MLP with modality dropout 0.25
- **F3 missing image 30%**: train the fusion MLP with modality dropout 0.25
- **F4 3 classes at 5%**: weight the loss by inverse class frequency (train)
- **F5 val->train leak 10%**: removed 714 train rows that duplicate val rows
- **F6 drop 90% of women (train)**: importance weights from gender (clipped at 10, max weight 6.6); oversample small classes in train to half the median class size
- **F6 colour cast 30% (train)**: importance weights from image (clipped at 10, max weight 3.5)
- **F7 column renamed**: renamed column 'base_colour' back to 'baseColour'
- **F7 year as text**: cast 'year' to numeric (1870 unparseable values -> null); filled 1870 nulls in 'year' with the train median 2012
- **F7 usage all null**: dropped feature 'usage' (100% null: no signal left)
- **F8 leaked usage codes**: blanked 'usage' on 20179 train rows whose value never appears in val (leaked codes); dropped feature 'usage' (54% null: no signal left)
- **F8 watermark 6 classes**: painted out the corner stamp on 3186 train images (background colour); the rest of each photo is kept
