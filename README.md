# Self-Healing ML Agent (v4, in progress)

An agent that detects, diagnoses and repairs data and model failures in a **multimodal (image + text + tabular) ML pipeline**, and measures how well it does that on a benchmark of planted faults.

See [BUILD_PLAN.md](BUILD_PLAN.md) for the full design. The previous tabular-only version (v3) is in [`legacy/v3`](legacy/v3) and tagged `v3-tabular`.

## Status

| Week | Scope | State |
|---|---|---|
| 1 | Data, contract, locked splits, embedding cache, fusion MLP + LightGBM, clean baseline | ✅ done |
| 2 | Fault bench + diagnostics | next |
| 3–8 | Agent, unseen faults, benchmark, uploads, production service | planned |

## Week 1: foundation

- **Dataset:** [Fashion Product Images (Small)](https://huggingface.co/datasets/ashraq/fashion-product-images-small), pinned to a fixed revision. Each item has a product image, a product name (text) and tabular attributes. The target is `articleType`, restricted to the 12 most frequent classes.
- **Contract:** [`shagent/data/contract.yaml`](shagent/data/contract.yaml) declares the target, the modalities, the tabular columns, null limits, and the columns that must never be features (`masterCategory` and `subCategory` are parent categories of the target, so using them would leak the label).
- **Locked splits:** stratified 60/20/20. The test split's ids are hashed into `splits.lock.json`, and every later run checks the hash. Faults and repairs only ever touch train/val; test is scored once per run for the final report.
- **Embeddings:** open_clip `ViT-B-32` image and text embeddings, cached **by content hash**. When a fault or repair changes an image or text, only that row is re-embedded. The cache is written in shards, so an interrupted run resumes.
- **Models:** a late-fusion MLP (one projection per modality, ready for modality dropout later) and LightGBM on concatenated features. Tabular encoders are fitted on train only.
- **Baseline:** both models × modality subsets × 3 seeds → [`results/baseline_clean.md`](results/baseline_clean.md).
  Clean test macro-F1: **fusion MLP 0.9947**, LightGBM 0.9925 (all modalities). Text alone reaches 0.986, image alone 0.955 and tabular alone 0.57, so product titles carry most of the signal. Later weeks' text faults are therefore the hardest test of the agent.

## Run it

Requires Python 3.11 or 3.12. Everything runs on CPU. The first embedding pass over ~30k images takes a while; after that it's cached.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

python -m shagent.cli all          # download → prepare → split → embed → baseline
pytest -q                          # tests use a tiny synthetic dataset, no network
```

Individual steps: `download`, `prepare`, `split`, `embed`, `baseline` (options: `--models mlp lgbm`, `--seeds 42 43 44`, `--batch-size 64`).

## Layout

```
shagent/
├── config.py            paths, pinned dataset revision, embedding model
├── data/                contract, download, prepare, locked splits
├── features/            content-addressed cache, CLIP embedder, tabular encoder, feature sets
├── models/              fusion MLP, LightGBM, metrics
├── baseline.py          clean baselines and report
└── cli.py
tests/                   synthetic fixtures, no network
results/                 committed baseline numbers
legacy/v3/               previous tabular-only version
```

## Data license

The dataset is a mirror of the Kaggle "Fashion Product Images" dataset. Check its license on the source page before redistributing; this repo only commits code and result numbers, never the data.
