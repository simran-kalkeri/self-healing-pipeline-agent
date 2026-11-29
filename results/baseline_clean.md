# Clean baseline

Dataset `ashraq/fashion-product-images-small` @ `3859c76db2`, 30 classes, splits {'train': 22421, 'val': 7438, 'test': 7531}.
Embeddings: `ViT-B-32/laion2b_s34b_b79k`. Seeds: [42, 43, 44]. Commit `47a6ae4`.

Macro-F1, mean ± std over seeds. Test is the locked split, scored only for full-modality models.

| Model | Modalities | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| mlp | all | 0.9536 ± 0.0010 | 0.9530 ± 0.0028 | 0.9617 |
| mlp | image | 0.9213 ± 0.0003 | — | — |
| mlp | text | 0.7163 ± 0.0025 | — | — |
| mlp | tabular | 0.4165 ± 0.0050 | — | — |
| mlp | image+tabular | 0.9373 ± 0.0014 | — | — |
| lgbm | all | 0.9391 ± 0.0010 | 0.9357 ± 0.0022 | 0.9550 |
| lgbm | image | 0.9065 ± 0.0017 | — | — |
| lgbm | text | 0.6495 ± 0.0003 | — | — |
| lgbm | tabular | 0.4259 ± 0.0026 | — | — |
| lgbm | image+tabular | 0.9227 ± 0.0005 | — | — |
