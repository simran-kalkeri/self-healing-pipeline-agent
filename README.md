# Self-Healing ML Agent (v4, in progress)

An agent that detects, diagnoses and repairs data and model failures in a **multimodal (image + text + tabular) ML pipeline**, and measures how well it does that on a benchmark of planted faults.

See [BUILD_PLAN.md](BUILD_PLAN.md) for the full design. The previous tabular-only version (v3) is in [`legacy/v3`](legacy/v3) and tagged `v3-tabular`.

## Status

| Week | Scope | State |
|---|---|---|
| 1 | Data, contract, locked splits, embedding cache, fusion MLP + LightGBM, clean baseline | ✅ done |
| 2 | Fault bench (F1–F8) + diagnostics, measured on the real data | ✅ done |
| 3 | Agent core (LangGraph loop, repairs, rollback, budget, traces) | ✅ done |
| 4 | Unseen faults (profile diff, error slices, generated repairs, skills, escalation) | ✅ done |
| 5 | Full benchmark: held-out faults U1–U8, rules vs LLM vs random, ablations | next |
| 6–8 | Uploads, production service | planned |

## Week 1: foundation

- **Dataset:** [Fashion Product Images (Small)](https://huggingface.co/datasets/ashraq/fashion-product-images-small), pinned to a fixed revision. Each item has a product image, a product title (text) and tabular attributes. The target is `articleType`, restricted to the 30 most frequent classes (37,390 items). The class set includes groups that are easy to confuse: casual, sports and formal shoes; heels, flats, sandals and flip-flops; jeans, trousers, track pants and shorts; handbags and clutches.
- **Label words are removed from the titles.** Most titles end with their category ("Puma Men Black **Casual Shoes**"). In a first 12-class version, text alone scored 0.986 macro-F1, so the model was mostly string matching. The contract now removes every category word before any model sees the text ("Puma Men Black"). The model has to combine the image, the brand, colour and style words, and the tabular attributes. The unmasked title is kept as `text_raw`, an excluded column.
- **Contract:** [`shagent/data/contract.yaml`](shagent/data/contract.yaml) declares the target, the modalities, the tabular columns, null limits, and the columns that must never be features (`masterCategory` and `subCategory` are parent categories of the target, so using them would leak the label).
- **Near-duplicates are grouped before splitting.** The catalogue lists some products twice under different ids (same title, a re-saved or slightly re-cropped photo). 3,205 rows belong to such groups. With a plain random split, about 540 train items had a twin in val, so validation was quietly inflated: the leakage fault F5, occurring naturally. Items are matched on equal masked title + difference hash (≤10 bits) + thumbnail correlation (≥0.97), joined with union-find, and every group stays in one split ([`shagent/data/dedup.py`](shagent/data/dedup.py)).
- **Locked splits:** stratified, group-aware 60/20/20 (22,421 / 7,438 / 7,531). The test split's ids are hashed into `splits.lock.json`, and every later run checks the hash. Faults and repairs only ever touch train/val; test is scored once per run for the final report.
- **Embeddings:** open_clip `ViT-B-32` image and text embeddings, cached **by content hash**. When a fault or repair changes an image or text, only that row is re-embedded. The cache is written in shards, so an interrupted run resumes.
- **Models:** a late-fusion MLP (one projection per modality, ready for modality dropout later) and LightGBM on concatenated features. Tabular encoders are fitted on train only.
- **Baseline:** both models × modality subsets × 3 seeds → [`results/baseline_clean.md`](results/baseline_clean.md).

  | Model | Modalities | Macro-F1 (mean ± std, 3 seeds) |
  |---|---|---|
  | Fusion MLP | all | **0.953 ± 0.003** test (0.954 val, 96.2% accuracy) |
  | LightGBM | all | 0.936 ± 0.002 test |
  | Fusion MLP | image + tabular | 0.937 val |
  | Fusion MLP | image | 0.921 val |
  | Fusion MLP | text (masked) | 0.716 val |
  | Fusion MLP | tabular | 0.417 val |

  Every modality adds signal: fusion beats the best single modality by 3.2 points. That leaves about 290 test errors for later error-slice analysis.

## Week 2: fault bench and diagnostics

- **Injectors F1–F8** ([`shagent/faults`](shagent/faults)): label noise (flips within the same parent category, e.g. casual ↔ sports shoes), corrupted images (blur, noise, JPEG, blank), missing text or images, class imbalance, val→train leakage (exact and re-saved near-duplicates), distribution shift (an under-sampled subgroup or a colour cast), schema breaks (rename, retype, all-null), and spurious shortcuts (leaked label codes, or watermarks on images). Each one returns the broken dataset plus ground truth (which rows, columns and classes it changed). None of them ever touches the locked test split.
- **Diagnostics** ([`shagent/diagnostics`](shagent/diagnostics)), which see only train and val:

  | Tool | Method |
  |---|---|
  | `schema_check` | Contract validation, plus a suggestion for the renamed column |
  | `missing_modality` | Rows with no text or no readable image |
  | `class_balance` | Each class's share of train vs val |
  | `label_issues` | Confident learning on out-of-fold probabilities |
  | `image_quality` | Pixel statistics (flat-background noise, Laplacian blur, JPEG blockiness), plus how well each image matches its own title |
  | `leakage` | Exact (bytes + title) and near-duplicate (hash + thumbnail, same matcher as the split) rows across splits |
  | `drift` | PSI per column, plus a classifier trained to tell train embeddings from val |
  | `shortcut` | Label association much stronger in train than in val; class-specific corner stamps |

- **A missing modality degrades the model instead of crashing it:** it becomes a zero vector.
- **Bench** (`python -m shagent.cli bench-detect`): injects each fault into the real data, trains the fusion MLP on the broken data, scores it on the clean test split, and scores the matching diagnostic against the ground truth → [`results/fault_bench_detect.md`](results/fault_bench_detect.md).

**Results** (seed 42, clean test macro-F1 0.950):

| Scenario | Test macro-F1 Δ | Expected tool | Detected | Located | Row recall / precision |
|---|---|---|---|---|---|
| F1 label noise 20% | −0.017 | label_issues | ✅ | articleType | 80% / 83% |
| F2 corrupt images 25% | +0.002 | image_quality | ✅ | image | 92% / 97% |
| F3 missing text 40% | +0.001 | missing_modality | ✅ | text | 100% / 100% |
| F3 missing image 30% | −0.001 | missing_modality | ✅ | image | 100% / 100% |
| F4 3 classes at 5% | −0.011 | class_balance | ✅ | all 3 classes | — |
| F5 val→train leak 10% | +0.002 | leakage | ✅ | image, text | 96% / 100% |
| F6 drop 90% of women | −0.022 | drift | ✅ | gender | — |
| F6 colour cast 30% | +0.002 | drift | ✅ | image | 59% / 100% |
| F7 column renamed | **pipeline crashes** | schema_check | ✅ | baseColour (+ rename hint) | — |
| F7 year as text | −0.000 | schema_check | ✅ | year | — |
| F7 usage all null | −0.009 | schema_check | ✅ | usage | — |
| F8 leaked usage codes | −0.024 | shortcut | ✅ | usage | 100% / 100% |
| F8 watermark 6 classes | −0.013 | shortcut | ✅ | image | 100% / 100% |

What this shows:

- **All 13 faults are caught by the intended tool, and no tool fires on clean data.**
- **The damaging faults are the quiet ones.** Shortcuts (−2.4 pts), subgroup shift (−2.2), label noise (−1.7) and imbalance (−1.1 overall, far more on the 3 starved classes) cost the most, and none of them raise an error. A rename crashes the pipeline outright, which is loud but easy to fix.
- **Some faults barely move test F1 but still matter.** Leakage inflates validation, so model selection and early stopping are made on a lie. Corrupted or missing inputs are absorbed by the other modalities. Detection is needed exactly because test F1 alone would miss them.
- **Side effects are reported honestly.** F2 and F8 tabular also trigger `drift`, and the women-subgroup drop also triggers `class_balance`; Week 3's agent has to rank these to choose the right repair.
- Colour-cast row recall is 59% because the drift classifier only flags the images it is confident about; the shift itself is found with AUC 1.00.

## Week 3: the agent

A LangGraph loop ([`shagent/agent/graph.py`](shagent/agent/graph.py)) that diagnoses the data, decides on a repair, applies it, measures the result, and keeps or rolls back the change:

```
contract_check ─┬─> diagnose ─> train_eval ─> record ─> validate ─┬─> decide ─> repair ─┐
                └──(contract broken: skip the other tools)──^      └─> final_report      │
      ^─────────────────────────────────────────────────────────────────────────────────┘
```

- **Repairs are pure functions on versions** ([`shagent/repairs`](shagent/repairs)). A `Version` holds the dataset, the effective contract, the training config and sample weights; a repair returns a child version and never mutates its parent, so a rollback is exact. Repairs change **train rows only** (pipeline-level fixes such as mapping a renamed column back apply to every row, as they would to new data). At most 20% of train rows can be dropped in total and no class can be removed, so the agent cannot buy val F1 by deleting hard rows.
- **12 actions with typed params:** `REPAIR_SCHEMA`, `DEDUPLICATE`, `RELABEL_OR_DROP_NOISY`, `DROP_CORRUPT_IMAGES`, `DROP_FEATURE` (blank leaked values, paint out a corner stamp, or drop a column), `MODALITY_DROPOUT_TRAINING`, `CLASS_WEIGHTS`, `RESAMPLE_TRAIN_ONLY`, `IMPORTANCE_REWEIGHT`, `SWITCH_MODEL`, `TUNE_HYPERPARAMETERS`, `STOP`.
- **Every repair is judged in the next loop, against the version it was applied to** (this fixes v3's scoring bugs):
  - success → score += max(Δval F1, 0) + 0.01·finding resolved + 0.05·crash fixed;
  - failure → score −= 0.01 + max(−Δval F1, 0), and the repair is **rolled back**;
  - an action that fails twice is marked ineffective for the run.
  - `DEDUPLICATE` and `REPAIR_SCHEMA` are judged by the finding alone: removing leaked twins *lowers* the inflated val F1, and a crashed pipeline has no F1. Mitigations (class weights, reweighting, modality dropout) leave the finding firing, so they count as success when val F1 does not drop and the finding is then marked handled.
- **Policies** ([`shagent/agent/policy.py`](shagent/agent/policy.py)):
  - `RulePolicy`: a fixed priority order (schema → leakage → missing modality → image quality → shortcut → labels → drift → balance) and a playbook of actions per finding. This is the baseline the LLM must beat.
  - `LLMPolicy`: reads only the compact `DiagnosticReport` JSON, the step history and the action scores, and returns a Pydantic `Decision` (diagnosis, cited evidence, action, params, confidence). An invalid answer is retried once with the error, then the rules take over; a guardrail forces the schema fix first; responses are cached by prompt hash. Groq (`llama-3.3-70b-versatile`, temperature 0) via `GROQ_API_KEY` in `.env`.
  - `RandomPolicy`: a random valid action per step (benchmark baseline).
- **Stop conditions:** `HEALTHY` (no open findings), `NOTHING_LEFT` (every known repair tried), `STAGNATION` (3 steps without success), `POLICY_STOP`, `MAX_STEPS`, and LLM-call / token / wall-time budgets.
- **Traces:** each node writes a line to `runs/<id>/trace.jsonl`; each run writes `report.json` and `report.md`. The locked test split is scored once, at the end, for the initial and the final version.

**Heal bench** (`python -m shagent.cli heal`, rule policy, seed 42) → [`results/heal_bench_rules.md`](results/heal_bench_rules.md). Recovery is the share of the lost test macro-F1 won back, shown when the fault cost at least 0.005:

| Scenario | Test F1 broken → after | Recovery | Repairs kept |
|---|---|---|---|
| clean | 0.950 → 0.950 | — (no change, stops `HEALTHY`) | — |
| F7 column renamed | **crash** → 0.950 | restored | REPAIR_SCHEMA |
| F4 3 classes at 5% | 0.939 → 0.947 | **78%** | CLASS_WEIGHTS |
| F8 watermark 6 classes | 0.937 → 0.947 | **74%** | DROP_FEATURE (stamp painted out) |
| F8 leaked usage codes | 0.926 → 0.943 | **72%** | DROP_FEATURE, REPAIR_SCHEMA |
| F7 usage all null | 0.941 → 0.943 | 26% | REPAIR_SCHEMA (drop the empty feature) |
| F6 drop 90% of women | 0.928 → 0.931 | 15% | IMPORTANCE_REWEIGHT, RESAMPLE_TRAIN_ONLY |
| F1 label noise 20% | 0.933 → 0.935 | 12% | RELABEL_OR_DROP_NOISY |
| F2, F3 ×2, F5, F6 colour cast, F7 year as text | no real loss | — | the matching repair, test F1 within ±0.003 |

What this shows:

- **On the six faults that cost F1, the rule agent wins back 46% on average, and restores the crashed pipeline.** It never ends worse than the broken model by more than 0.003 (seed noise), and on clean data it changes nothing.
- **Rollback catches bad repairs.** In the first run, removing watermarked photos lost real image signal; the agent measured −0.005 val F1, rolled it back twice and stopped. Painting the stamp out instead keeps the photo and recovers 74%.
- **Weak spots, stated plainly:** label noise is found well (80% recall) but only 12% of the loss comes back, because some relabels are wrong; the women-subgroup drop and the all-null column lose signal that reweighting cannot recreate. These are where an LLM choosing params (or a stricter drop), and Week 4's error-slice analysis, have to do better.
- The LLM policy is implemented and tested with a scripted model; its real-data run, against these rule-based numbers and a random baseline, is part of the Week 5 benchmark.

## Week 4: faults the agent has no tool for

The eight diagnostics only find the faults they were written for. Week 4 adds a layer that knows nothing about specific faults: it compares the data and the model against a **reference profile** of the clean pipeline, and when something changed that no known tool explains, the agent investigates, writes a repair in a sandbox, or escalates to a human.

- **Per-row view** ([`shagent/generic/view.py`](shagent/generic/view.py)): every row is turned into fault-agnostic features. These are the tabular columns; text length, digit, upper-case, non-ASCII and out-of-vocabulary rates; and image brightness, colour, saturation, sharpness, blockiness, corner and size statistics.
- **Reference profile** (`python -m shagent.cli profile`, [`shagent/generic/reference.py`](shagent/generic/reference.py)): category shares, numeric quantiles, embedding samples and clusters from the clean data, plus the clean model's per-slice val error rate, label-suspect rate, per-class F1 and calibration.
- **Two generic signals** ([`shagent/generic/signals.py`](shagent/generic/signals.py)):
  - `profile_shift` runs before training. Per split and column it checks PSI, new category values, null rate, values outside the reference range, a KS test, and a domain classifier on the embeddings. It names the columns and the rows that changed.
  - `error_slices` runs after training. It looks for slices where val error or the train label-suspect rate grew **beyond the overall change**, for classes whose F1 dropped, and for worse calibration. Slices are categories, numeric bins and embedding clusters.
- **Explained or not:** a generic signal on a column that a known finding covers is treated as a side effect of that fault. This only holds while the known finding still has repairs to try, or after one of them fixed it. A mitigation such as reweighting explains only *shape* changes (PSI, KS, AUC), not new values, nulls or out-of-range values. Anything left over is an unknown fault.
- **Investigation** ([`shagent/agent/investigate.py`](shagent/agent/investigate.py)): the LLM proposes 1–3 hypotheses, each with a test. The tests are read-only tools: `compare`, `error_rate`, `value_counts`, `crosstab` and `sample_rows`, with values scrubbed of PII. The tests run. In a second round the LLM reads the results and returns a verdict per hypothesis, a diagnosis and an action: `GENERATED_REPAIR` or `ESCALATE`.
- **Generated repairs in a sandbox** ([`shagent/repairs/sandbox.py`](shagent/repairs/sandbox.py), [`generated.py`](shagent/repairs/generated.py)):
  - The code is checked against an AST allow-list. Only pandas, numpy, re, math, datetime and PIL can be imported. There is no `open`, `eval`, `exec`, `getattr`, dunder access, file I/O or system calls.
  - It runs in a separate `python -I` process with restricted builtins and a time limit.
  - The output must keep the same rows, ids and columns, and numeric columns must stay numeric. At most 80% of the rows in scope may change, and at least half of the changed rows must be ones the signal flagged.
  - Then it is judged like any other repair, with rollback.
- **Skill library** ([`shagent/agent/skills.py`](shagent/agent/skills.py)): a kept generated repair is saved with the signature of the signal it fixed, for example `shift|usage|new values`. The next time a similar signature fires (Jaccard ≥ 0.5), the rule policy reuses the skill **without an LLM**.
- **Escalation** ([`shagent/agent/incident.py`](shagent/agent/incident.py)): when nothing applies, the agent stops with `ESCALATED` and writes `incident.md`. It lists what changed, where, the evidence, the hypotheses tested, and what was tried.

**Unknown-fault bench** (`python -m shagent.cli bench-unknown`, seed 42) → [`results/unknown_bench.md`](results/unknown_bench.md). The dev faults D1–D5 ([`shagent/faults/dev_unknown.py`](shagent/faults/dev_unknown.py)) are not among the F1–F8 families. The held-out faults U1–U8 are kept for Week 5, and no threshold was tuned on them.

| Scenario | Known tools | Generic signal names | Rule agent (no LLM) |
|---|---|---|---|
| clean | none | nothing (silent) | — |
| D1 dark photos in usage=Sports | none | image brightness / colour | escalates, nothing changed |
| D2 stale default year (40%) | drift | year | escalates, nothing changed |
| D3 truncated titles, gender=Women | drift | text length, text embedding; Flats errors | escalates, nothing changed |
| D4 season re-coded (60%) | drift | season: 60% new values | reweights (drift), then escalates on the new values |
| D5 label noise in season=Winter | none | label suspects in season=Winter 2% → 30% | escalates, nothing changed |

What this shows:

- **No false alarm on clean data, and every dev fault is noticed and located.** This includes D1 and D5, which no known tool fires on. The generic layer also notices and locates 14 of the 15 known-fault variants. The exception is F5 (val→train leak), which copies real rows and so changes no distribution. That is exactly why the dedicated leakage tool exists.
- **Without an LLM, the right outcome is to escalate, and the agent does.** It writes an incident report and makes no harmful change. On D4 the drift tool also fires, so the rules first try reweighting (test F1 0.954 → 0.951, within seed noise). Reweighting cannot explain new category values, so the agent still escalates.
- **Not yet measured on real data:** the LLM investigation and generated repairs. They are tested end to end with a scripted model: on D4 the LLM tests its hypotheses, writes a decoding repair and returns the pipeline to `HEALTHY`, and the rule policy then reuses that skill on a new D4 instance. The real-data run needs `GROQ_API_KEY` and is part of Week 5.
- **Sandbox limits:** an AST allow-list plus a separate process is a safety net, not isolation. A container with no network access comes with the Week 7 service.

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

Individual steps: `download`, `prepare`, `split`, `embed`, `baseline`, `bench-detect`, `heal`, `profile` (build the reference profile), `bench-unknown` (options: `--policy rules|llm|random`, `--max-steps 6`, `--only F1 F7`, `--models mlp lgbm`, `--seeds 42 43 44`, `--batch-size 64`).

## Layout

```
shagent/
├── config.py            paths, pinned dataset revision, embedding model
├── data/                contract, download, prepare, locked splits
├── features/            content-addressed cache, CLIP embedder, tabular encoder, feature sets
├── models/              fusion MLP, LightGBM, metrics
├── faults/              F1–F8 injectors with ground truth, dev faults D1–D5
├── diagnostics/         one detection tool per fault family
├── generic/             per-row view, reference profile, profile_shift / error_slices
├── repairs/             versioned pipeline state, 14 repair actions, sandbox, generated repairs
├── agent/               LangGraph loop, policies, investigation, skills, incidents, traces
├── fault_bench.py       inject → embed → diagnose → train → score
├── heal_bench.py        inject → agent repairs → score on the locked test split
├── unknown_bench.py     clean + D1–D5 + F1–F8: do the generic signals notice and locate it?
├── baseline.py          clean baselines and report
└── cli.py
tests/                   synthetic fixtures, no network
results/                 committed baseline, detection and heal bench numbers
legacy/v3/               previous tabular-only version
```

## Data license

The dataset is a mirror of the Kaggle "Fashion Product Images" dataset. Check its license on the source page before redistributing; this repo only commits code and result numbers, never the data.
