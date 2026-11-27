# Clean baseline

Dataset `ashraq/fashion-product-images-small` @ `3859c76db2`, 12 classes, splits {'train': 16369, 'val': 5457, 'test': 5457}.
Embeddings: `ViT-B-32/laion2b_s34b_b79k`. Seeds: [42, 43, 44]. Commit `db3f185`.

Macro-F1, mean ± std over seeds. Test is the locked split, scored only for full-modality models.

| Model | Modalities | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| mlp | all | 0.9943 ± 0.0001 | 0.9947 ± 0.0003 | 0.9944 |
| mlp | image | 0.9548 ± 0.0005 | — | — |
| mlp | text | 0.9855 ± 0.0005 | — | — |
| mlp | tabular | 0.5655 ± 0.0040 | — | — |
| mlp | image+tabular | 0.9739 ± 0.0003 | — | — |
| lgbm | all | 0.9920 ± 0.0002 | 0.9925 ± 0.0002 | 0.9919 |
| lgbm | image | 0.9504 ± 0.0013 | — | — |
| lgbm | text | 0.9817 ± 0.0005 | — | — |
| lgbm | tabular | 0.5722 ± 0.0014 | — | — |
| lgbm | image+tabular | 0.9714 ± 0.0008 | — | — |
