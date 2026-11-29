# Fault bench: impact and detection (known faults F1–F8)

One injection per scenario (seed 42). Faults touch train/val only; the model is a fusion MLP on all modalities, scored on the locked clean test split.
*Located*: the tool named the broken column/modality or class. Row recall/precision are over the row ids recorded by the injector (only for faults that change rows).

| Scenario | Test macro-F1 | Δ vs clean | Expected tool | Detected | Located | Row recall | Row precision | Other tools that fired |
|---|---|---|---|---|---|---|---|---|
| clean | 0.9498 | — | — | — | — | — | — | — |
| F1 label noise 20% | 0.9327 | -0.0171 | label_issues | yes | articleType ✓ | 80% | 83% | — |
| F2 corrupt images 25% | 0.9517 | +0.0020 | image_quality | yes | image ✓ | 92% | 97% | drift |
| F3 missing text 40% | 0.9504 | +0.0006 | missing_modality | yes | text ✓ | 100% | 100% | — |
| F3 missing image 30% | 0.9484 | -0.0014 | missing_modality | yes | image ✓ | 100% | 100% | — |
| F4 3 classes at 5% | 0.9385 | -0.0113 | class_balance | yes | classes ✓ (Formal Shoes, Heels, Socks) | — | — | — |
| F5 val->train leak 10% | 0.9519 | +0.0021 | leakage | yes | image, text ✓ | 96% | 100% | — |
| F6 drop 90% of women (train) | 0.9281 | -0.0216 | drift | yes | gender ✓ | — | — | class_balance |
| F6 colour cast 30% (train) | 0.9512 | +0.0015 | drift | yes | image ✓ | 59% | 100% | — |
| F7 column renamed | pipeline crashed | — | schema_check | yes | baseColour ✓ | — | — | — |
| F7 year as text | 0.9495 | -0.0003 | schema_check | yes | year ✓ | — | — | — |
| F7 usage all null | 0.9409 | -0.0089 | schema_check | yes | usage ✓ | — | — | — |
| F8 leaked usage codes | 0.9263 | -0.0235 | shortcut | yes | usage ✓ | 100% | 100% | drift |
| F8 watermark 6 classes | 0.9371 | -0.0127 | shortcut | yes | image ✓ | 100% | 100% | — |

Tools that fire on clean data: none.

## What each expected tool reported

- **F1 label noise 20%** — 4305 train rows (19.2%) look mislabelled
- **F2 corrupt images 25%** — 5341 images (17.9%) look corrupted: blank 1327, blurred 2760, noisy 1453, compressed 1123, image_text_mismatch 12
- **F3 missing text 40%** — text missing for 40.0% of rows
- **F3 missing image 30%** — image missing for 30.0% of rows
- **F4 3 classes at 5%** — Formal Shoes: train share 5% of val share, Socks: train share 5% of val share, Heels: train share 5% of val share
- **F5 val->train leak 10%** — 714 train rows duplicate a val row (372 exact, 342 near)
- **F6 drop 90% of women (train)** — gender: PSI 0.76, image: train-vs-val AUC 0.65, text: train-vs-val AUC 0.66
- **F6 colour cast 30% (train)** — image: train-vs-val AUC 1.00
- **F7 column renamed** — baseColour: missing_column (not present)
- **F7 year as text** — year: dtype (expected numeric, got object)
- **F7 usage all null** — usage: null_fraction (100.0% null > limit 5.0%)
- **F8 leaked usage codes** — usage: label association +0.38 higher in train
- **F8 watermark 6 classes** — corner stamps on 14.2% of train vs 0.1% of val images
