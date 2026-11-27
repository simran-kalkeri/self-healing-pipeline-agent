# Self-Healing ML Agent — Build Plan (v4)

> An autonomous agent that **detects, diagnoses and repairs data and model failures in a multimodal (image + text + tabular) ML pipeline**, including **failure types it was never programmed for**, on **datasets and training code that users upload**. It proves this with a benchmark of planted faults, part of which is held out from development.
>
> Sections 1–13 cover the core agent. Sections 14–18 add unseen faults, uploads and production readiness.

Target resume line (fill in real numbers at the end):

> **Self-Healing ML Agent** — LangGraph agent that diagnoses and repairs failures in multimodal ML pipelines (label noise, corrupted images, missing modalities, leakage, drift). Detected **X%** of planted faults and recovered **Y%** of lost macro-F1 across **N** fault scenarios, beating rule-based and random-fix baselines.

How it differs from EchoLens: EchoLens is an LLM *product* over text. This project is about *training ML models and keeping them working when the data breaks*, across three modalities.

---

## 1. Keep, fix, delete (from the current repo)

| Keep | Fix | Delete / replace |
|---|---|---|
| LangGraph loop (detector → … → validator) | SMOTE and GridSearch run on all data before the split (leakage) | Synthetic `age/gender/income` generator |
| Action scoring memory, retroactive credit, INEFFECTIVE list | `memory_agent` scoring doesn't match README (0.10 vs `max(improvement, 0.01)`); first attempt measured from F1 = 0.0 | `ADD_MISSING_COLUMNS` that fills with random values |
| Stop conditions (GOAL_REACHED, CLOSE_ENOUGH, STAGNATION, MAX) | Hard-coded `REQUIRED_COLS` → read from a dataset contract | Single 1,000-line `pipeline.py` |
| Streamlit dashboard shell | 3-layer regex JSON parsing → structured output with a Pydantic schema | `progress.md` (out of date) |

Tag the current state as `v3-tabular` before starting so the old version stays reachable.

---

## 2. Dataset

You want **one dataset where every row has an image, a text field and tabular columns**, so "multimodal" is real and not three separate toy tasks.

- **Primary:** *Fashion Product Images (Small)* (Kaggle): product image + product name text + tabular attributes (gender, season, base colour, usage, year). Target: `masterCategory` or `articleType` (pick ~10 frequent classes). Around 44k rows, small images, runs on CPU / free Kaggle GPU.
- **Alternative:** *PetFinder.my Adoption Prediction* (image + description + tabular, target = adoption speed). Harder task, more interesting text.
- Check each dataset's license and terms before committing data or derived files; commit only a download script, not the data.

### Splits (important for credibility)
```
train (60%) ─ the agent may modify this
val   (20%) ─ the agent measures itself here every loop
test  (20%) ─ LOCKED, clean, never seen by the agent; used once per run for the final report
```
Faults are injected into **train (and val where the fault requires it, e.g. drift)**, never into test. That way "recovered F1" is measured honestly.

---

## 3. Model (keep it fast so the loop is cheap)

1. Precompute and cache embeddings once:
   - image → CLIP ViT-B/32 image embedding (`open_clip`)
   - text → CLIP text embedding or `bge-small`
   - tabular → one-hot / standardized
2. **Fusion classifier** on the concatenated features: start with a small MLP (PyTorch) and LightGBM as a second model type.
3. Optional heavier action: fine-tune the last layers of the image encoder (only offered when the agent decides the image modality is the bottleneck).

Training one fusion model on cached embeddings takes seconds, so the agent can afford 10+ loops per scenario.

---

## 4. Fault bench (the heart of the evaluation)

Each fault is a function `inject(dataset, severity, seed) -> (broken_dataset, ground_truth)`. The ground truth records exactly what was broken (which rows, which column, which modality) so detection can be scored.

| ID | Fault | How it's injected | Ground truth | Expected fix |
|---|---|---|---|---|
| F1 | Label noise | flip 10/20/30% labels (uniform and class-confusable) | flipped row ids | detect with confident learning → relabel or drop |
| F2 | Corrupted images | blur / Gaussian noise / JPEG / blank on 15–40% of images | corrupted row ids | detect outliers in CLIP space → drop image, fall back to text+tabular for those rows |
| F3 | Missing modality | remove the text (or image) for 30–60% of rows | affected rows | modality-dropout training / per-modality fallback model |
| F4 | Class imbalance | downsample 2–3 classes to 5% | affected classes | class weights or resampling **inside the train split only** |
| F5 | Train/test leakage | copy 10% of val rows into train (exact + near-duplicate images) | duplicated ids | near-duplicate detection on embeddings → dedupe |
| F6 | Distribution shift | val gets a different season/year mix or a colour cast on images | shifted feature | drift detection → reweight training data (importance weighting) or retrain on recent slice |
| F7 | Schema break | tabular column renamed / type changed / all-null | column name | contract check → map / cast / drop column |
| F8 | Spurious shortcut | a watermark or tabular column that leaks the label in train only | shortcut feature | slice + feature-importance check → remove feature |
| C* | Compound | 2–3 of the above at once | union | multi-step repair, correct ordering |

Run each fault at 2–3 severities × 3 seeds. That's your benchmark: roughly 8 single faults × 3 severities + 4 compound scenarios ≈ **28 scenarios × 3 seeds**.

---

## 5. Architecture

```
                ┌──────────────────────────────────────────────┐
                ▼                                              │
 contract_check → diagnose → train_eval → decide → repair → record → validate
  (schema)       (tools)    (val F1,     (LLM +   (fix      (memory,  (stop?)
                            per-slice)   rules)   actions)  scores)
                                                             │
                                                    final_report (locked test)
```

### Nodes
| Node | Job |
|---|---|
| `contract_check` | Validate the dataset against `contract.yaml` (columns, dtypes, allowed nulls, modalities). Cheap structural errors stop here. |
| `diagnose` | Run every diagnostic tool, produce a **structured `DiagnosticReport`** (see §6). No LLM. |
| `train_eval` | Train the current model config, compute val macro-F1, per-class F1, per-slice F1, per-modality ablation (image-only, text-only, tabular-only). |
| `decide` | LLM reads the report + history + action scores and returns a `Decision` (Pydantic): `diagnosis`, `evidence` (which report fields it relies on), `action`, `params`, `confidence`. Hard rules can override (e.g. contract errors first). |
| `repair` | Apply the action as a pure function returning a new dataset version + a changelog. Never mutates test. |
| `record` | Version the dataset (hash), log the step, update action scores (fixed scoring formula), retroactive credit. |
| `validate` | Stop conditions from v3, plus a **budget** (max LLM calls / tokens / wall time). |
| `final_report` | Train the final config, evaluate once on the locked clean test, write `report.json` + markdown. |

### Repo layout
```
self-healing-ml-agent/
├── shagent/
│   ├── data/          # download, contract.yaml, embedding cache, versioned datasets
│   ├── faults/        # one file per fault: inject() + ground truth
│   ├── diagnostics/   # label_noise.py, image_quality.py, drift.py, leakage.py, slices.py, contract.py
│   ├── repairs/       # one file per action, pure functions
│   ├── models/        # fusion MLP, LightGBM, training utils
│   ├── agent/         # graph.py, nodes.py, schemas.py (Pydantic), memory.py, prompts/
│   └── bench/         # run_bench.py, baselines.py, metrics.py
├── app/streamlit_app.py
├── tests/
├── results/           # committed benchmark tables + plots (small)
└── README.md
```

---

## 6. Diagnostic tools (real ML, not if-statements)

| Tool | Method | Output in report |
|---|---|---|
| Label noise | `cleanlab` `find_label_issues` on out-of-fold predicted probabilities | estimated noise rate, suspect row ids, most-confused class pairs |
| Image quality | blur (Laplacian variance), blank/constant check, CLIP-embedding outlier score (Isolation Forest or kNN distance) | % suspect images, examples |
| Missing modality | null / empty / placeholder counts per modality | % missing per modality |
| Modality contribution | val F1 of image-only, text-only, tabular-only, fused | which modality is weak or harmful |
| Leakage | exact hash + cosine > 0.98 near-duplicates between train and val | count, row ids |
| Drift | per-feature PSI for tabular, MMD / classifier two-sample test on embeddings | drift score per modality/feature |
| Imbalance | class distribution, per-class recall | minority classes |
| Slices | F1 per tabular value (season, gender, …) | worst slices vs. average |
| Shortcut | permutation importance + "train-only perfect predictor" check | suspicious features |

The LLM never sees raw data, only this report (compact JSON, ~1–2k tokens). That keeps it cheap and makes every decision explainable.

---

## 7. Repair actions

`RELABEL_OR_DROP_NOISY`, `DROP_CORRUPT_IMAGES`, `MODALITY_DROPOUT_TRAINING`, `FALLBACK_MODEL_FOR_MISSING`, `CLASS_WEIGHTS`, `RESAMPLE_TRAIN_ONLY`, `DEDUPLICATE`, `IMPORTANCE_REWEIGHT`, `REPAIR_SCHEMA`, `DROP_FEATURE`, `SWITCH_MODEL` (MLP ↔ LightGBM), `TUNE_HYPERPARAMETERS` (Optuna, small budget, CV inside train), `FINETUNE_IMAGE_ENCODER` (optional), `STOP`.

Every action has typed `params` (e.g. `{"threshold": 0.7}` for relabeling) so the LLM picks *how much*, not just *what*.

---

## 8. Evaluation protocol

### Metrics (per scenario, mean ± std over 3 seeds)
1. **Detection:** precision / recall / F1 of the flagged rows vs. ground truth (for row-level faults); correct fault type identified (yes/no) for the others.
2. **Recovery:** `(F1_after − F1_broken) / (F1_clean − F1_broken)` on the **locked test set**. 100% = fully back to clean performance.
3. **Efficiency:** loops, LLM calls, tokens, wall time.
4. **Safety:** % of runs where the agent made things *worse* than broken (should be ~0).

### Baselines
| Baseline | What it does |
|---|---|
| No-fix | train on the broken data |
| Random-fix | random valid action each loop, same budget |
| Rule-based | hand-written if/else from the diagnostic report (no LLM) |
| Agent (no memory) | LLM without action scores / history |
| **Agent (full)** | everything |

The rule-based baseline matters: if the LLM agent can't beat it, say so honestly and explain where the LLM helps (compound faults and choosing parameters, usually).

### Deliverables
- `results/bench_table.md`: rows = scenarios, columns = baselines, cells = recovery %.
- One plot: recovery % by fault type and severity.
- 3 written case studies (one success, one compound, one failure and why).

---

## 9. Engineering quality

- Pydantic schemas for `DiagnosticReport`, `Decision`, `RepairResult`.
- Unit tests: each `inject()` is reproducible by seed; each diagnostic finds its own fault on a tiny fixture; each repair never touches test; scoring formula.
- An integration test running one small scenario end to end with a mocked LLM (CI must not need an API key).
- GitHub Actions: ruff + pytest.
- Every run writes `runs/<id>/trace.jsonl` (each node's input/output) so the Streamlit app can replay it.
- LLM response cache keyed by prompt hash (cheap reruns, deterministic demos).
- `.env` for the Groq key; never commit it.

---

## 10. Streamlit demo

1. Pick a scenario (fault + severity + seed) or upload your own dataset that matches the contract.
2. Live trace: diagnosis → decision (with the evidence it cited) → repair → F1 change, step by step.
3. "Before vs after" gallery: flagged corrupted images, suspicious relabels.
4. Benchmark tab: the results table and plot.

Deploy on Streamlit Community Cloud using **cached traces** (no live training needed online).

---

## 11. Milestones

With sections 14–18 included, this is roughly **8 weeks** of work.

| Week | Goal | Done when |
|---|---|---|
| 1 | Data + model foundation | dataset downloaded, contract written, embeddings cached, fusion MLP + LightGBM trained on clean data, clean baseline F1 recorded, locked test split |
| 2 | Fault bench + known-fault diagnostics | F1–F8 injectors with ground truth, all diagnostic tools, unit tests showing each tool finds its fault |
| 3 | Agent core | new LangGraph nodes, Pydantic decisions, repairs, fixed memory scoring, budget, trace logging; one scenario runs end to end |
| 4 | Unseen-fault layer (§14) | reference profile + generic anomaly signals, error-slice discovery, sandboxed generated repairs, skill library, escalation report |
| 5 | Benchmark | all baselines, full bench incl. held-out faults U1–U8 (3 seeds), seen vs unseen results table, case studies |
| 6 | Bring your own data and code (§15) | upload + profiling + contract confirmation, adapter interface for user code, code runs in sandbox, code patches as diffs |
| 7 | Production service (§16–17) | FastAPI job API, worker queue, storage, approval mode, auth + limits, Docker Compose, deployed demo |
| 8 | Polish | frontend, README with results first, CI green, resume line with real numbers |

**If time is short, cut in this order:** F8 and F6 → `FINETUNE_IMAGE_ENCODER` → user code upload (keep dataset upload) → monitoring mode. Never cut the benchmark, the baselines or the held-out unseen faults: those are what make the project credible.

---

## 12. Pitfalls to avoid

- **Overfitting to val:** the agent loops on val many times; that's why the test set is locked and used once.
- **Leakage in repairs:** resampling, tuning and reweighting happen only inside train (or inside CV folds of train).
- **Cherry-picked results:** report all scenarios and seeds, including losses to the rule-based baseline.
- **LLM non-determinism:** temperature 0, response cache, report variance across seeds.
- **Scope creep:** three modalities via cached embeddings is enough; don't train big models from scratch.

---

## 13. README outline

1. One-paragraph pitch + GIF of the Streamlit trace
2. Results table (first screen, not the bottom)
3. Architecture diagram
4. Fault bench description
5. How diagnostics work
6. How to run (`make data`, `make bench`, `streamlit run app/streamlit_app.py`)
7. Limitations and honest failure cases

---

# Part 2 — Unseen faults, uploads, production readiness

## 14. Handling faults it has never seen

A list of known faults (F1–F8) can never be complete. The agent needs a second layer that **does not assume what kind of fault it is looking for**: it notices that *something* is off, works out *where*, and builds a fix itself if none of the existing ones fit.

### 14.1 Fault-agnostic detection: "what changed, and where are the errors?"
Save a **reference profile** whenever a dataset is known to be healthy (or the first time a user's dataset is accepted). Every later run is compared to it.

| Signal | What it catches without knowing the fault type |
|---|---|
| Profile diff per column/modality: dtype, null %, cardinality, value ranges, units/scale, text length and language, image size/brightness/aspect ratio | unit changes, new categories, encoding changes, swapped columns, rotated or resized images |
| Embedding drift per modality (MMD / two-sample classifier) | any change in what images or text look like |
| Training dynamics: per-sample loss, samples the model can't fit, loss curve shape | mislabeled or contradictory rows, broken preprocessing |
| Confidence and calibration change on val | silent degradation |
| Performance drop vs. reference, per class and per slice | anything that hurts accuracy |
| **Error-slice discovery:** cluster the misclassified val examples in embedding space and check for over-represented feature values | finds *where* the model fails, with no prior hypothesis |

**Error-slice discovery is the key piece.** It turns "F1 dropped" into a concrete group, for example "errors are 4x more common in rows where year >= 2017 and the image is unusually dark". The LLM gets a few example rows from the cluster plus the profile diff and writes a hypothesis.

### 14.2 Hypothesis, test, fix
1. The LLM proposes **1–3 hypotheses**, each with a quick test (e.g. "brightness differs between train and val, so compare histograms").
2. The test runs as a small read-only analysis function, and the result goes back to the LLM. Hypotheses that fail are dropped.
3. If an existing repair fits, use it.
4. If none fits, the LLM writes a **generated repair**: one Python function `repair(df: DataFrame) -> DataFrame` (or an image transform), restricted to an allowed set of libraries (pandas, numpy, PIL, sklearn).
   - It runs in the sandbox (§17) with no network, a time limit and a memory limit.
   - Generated checks must pass: same row count unless dropping was the stated intent, schema still matches the contract, at most X% of rows dropped.
   - It is kept only if val F1 improves **and** the rows it touched are where the errors were.
5. **Skill library:** a generated repair that works is saved with its description, the signals that triggered it, and its result. Next time similar signals appear, the agent retrieves it (embedding search over skill descriptions) instead of writing it again. This is how the system gets better over time.

### 14.3 Knowing when to give up
If no hypothesis survives or nothing improves within budget, the agent **stops and escalates**: it writes an incident report (what changed, where errors cluster, what it tried, what it suspects) for a human. Not making things worse counts as success too, and the safety metric in §8 measures it.

### 14.4 Proving it: held-out faults
Write a second set of faults **that are never mentioned in prompts, tool names or code while you develop**. Keep them in a separate folder and only use them when running the final benchmark.

| ID | Unseen fault |
|---|---|
| U1 | unit change in a numeric column (e.g. price x100, or cm to m) |
| U2 | two tabular columns swapped |
| U3 | images rotated 90 degrees or colour channels swapped (RGB/BGR) for a subset |
| U4 | text for one class translated into another language |
| U5 | duplicate rows with conflicting labels |
| U6 | label encoding differs between train and val (class ids shifted) |
| U7 | timestamp/timezone shift that breaks a time-based feature |
| U8 | placeholder text ("N/A", "lorem ipsum", "-") instead of real descriptions |

Report **seen vs unseen** recovery separately. A sentence like "recovered 81% of lost F1 on known faults and 54% on held-out faults it was never designed for" is far stronger than any single number.

---

## 15. Bring your own dataset and code

### 15.1 Dataset upload
- **Accepted formats:** CSV / Parquet for tables, plus a ZIP of images referenced by a filename column. Text can be a column.
- **Profiling and contract generation:** after upload, the service infers column types and modalities and proposes a `contract.yaml`. The user confirms the target column, the task type and the metric. Nothing runs until they confirm.
- **Splits:** if the user provides a holdout set, use it as the locked test. Otherwise create one (stratified, or **time-based** if there is a timestamp column; ask the user).
- **Limits:** maximum file size and row count; above that, diagnose on a sample and say so in the report.
- **Supported tasks:** start with classification, binary and multiclass. List regression and multilabel as future work rather than pretending to support them.

### 15.2 Code upload
Users bring their own training code, so failures can also come from **code** (a preprocessing bug, leakage in feature engineering, a wrong metric, a crash), not only from data.

Define a small **adapter interface** the user's code must implement:

    # user_pipeline.py
    def preprocess(df, fit: bool, state: dict) -> tuple[DataFrame, dict]: ...
    def train(train_df, val_df, config: dict) -> Any: ...      # returns a model
    def predict(model, df) -> ndarray: ...                     # class probabilities

Also accept a scikit-learn `Pipeline` saved with `skops`, so simple users don't have to write code. Avoid accepting pickles, since loading a pickle runs code.

What the agent can then do with code:
- Run it in the sandbox, catch exceptions and tracebacks, and diagnose the crash.
- Detect **code-level leakage**: for example, `preprocess` fitted on all data, or a feature that equals the target.
- Propose a fix as a **diff** to the user's file. It is never applied silently: the user sees it and accepts or rejects it, the same way your modernizer agent works.

### 15.3 What the user gets back
A downloadable bundle: the repaired dataset (or a script that reproduces the repair from the original), code patches as diffs, the trained model, `report.md` (what was wrong, the evidence, what changed, before and after metrics on the locked test), and the full trace.

---

## 16. Production architecture

```
 Frontend (Streamlit, or Next.js like EchoLens)
        |  upload / approve / view trace
        v
 FastAPI ---> Postgres (jobs, users, audit log)
        |
        +---> Object storage (MinIO locally / S3): uploads, dataset versions, artifacts
        |
        +---> Queue (Redis + RQ or Celery) ---> Worker(s)
                                                 +- LangGraph agent (checkpointed)
                                                 +- Sandbox containers for user and generated code
```

| Piece | Detail |
|---|---|
| Job API | `POST /jobs` (upload), `GET /jobs/{id}`, `GET /jobs/{id}/events` (server-sent events for live trace), `POST /jobs/{id}/approve`, `GET /jobs/{id}/artifacts` |
| Modes | **Auto** (apply fixes within limits), **Approve** (each fix waits for the user), **Report only** (diagnose, change nothing). Default to Approve for uploads. |
| Checkpointing | LangGraph checkpointer (SQLite/Postgres), so a crashed or paused job resumes from the last step. Approval mode needs this anyway. |
| Versioning and rollback | every repair creates a new dataset version (content hash) with a parent pointer; any version can be restored |
| Monitoring mode | optional: the user registers a dataset, then sends new batches via API; the agent compares each batch to the reference profile and opens a job only when something changes. This is the production use of "self-healing". |
| LLM resilience | timeouts, retries, a fallback provider or rule-based mode if the LLM is down, a token budget per job |
| Observability | structured logs, per-job cost (tokens, CPU time), simple metrics endpoint |
| Packaging | Docker Compose for local; one-click deploy config for the demo; CI builds images and runs tests |

---

## 17. Security and privacy (needed as soon as you accept uploads)

- **Uploaded and generated code is untrusted.** Run it only in a throwaway container: no network, read-only filesystem except a scratch folder, CPU/memory/time limits, non-root user, killed after the job. Never `exec` it inside the API or worker process.
- **No pickle loading** from users (use `skops`, ONNX or the adapter interface).
- **Upload hygiene:** file size caps, ZIP bomb protection (cap total uncompressed size and file count), reject paths with `..` or absolute paths, allowed file types only, image decoding with size limits.
- **Privacy:** the LLM receives only aggregated statistics and a few sampled rows. Add a PII scrub (emails, phone numbers, names) on sampled rows before they leave the server, and an option to send **no rows at all**. Say in the README what goes to the LLM provider.
- **Auth and limits:** API keys or simple login, per-user rate limits and job quotas, uploads auto-deleted after N days.
- **Audit log:** every applied change records who approved it, when, and the before/after versions.

---

## 18. Other gaps to close

| Gap | Why it matters | What to do |
|---|---|---|
| **Gaming the metric** | dropping hard rows or whole classes makes val F1 look better | cap rows dropped (e.g. at most 15%) and classes removed (0); report coverage alongside F1; always score on the untouched test |
| **Val set over-use** | dozens of loops on the same val set overfits to it | locked test (§2); for user uploads, also hold out a second "final check" split |
| **No ground truth for uploads** | you can't compute detection precision on a user's real data | evaluate the agent on the benchmark; for uploads, report only before/after metrics and say so |
| **Fault interaction** | fixing one fault can hide or create another | re-run full diagnosis after every repair, not just the targeted check; compound scenarios in the bench |
| **Explaining decisions** | users won't trust silent changes | every decision cites report fields; the final report explains each change in plain language |
| **Cost** | many loops with big prompts add up | compact reports, response cache, token budget per job, cost shown in the report |
| **Large data** | 1M-row uploads won't fit the loop | diagnose on stratified samples, cache embeddings, apply the final repair to the full data |
| **Reproducibility** | results must be re-runnable | fixed seeds, pinned dependencies, dataset hashes, LLM cache, `make bench` reproduces the table |
| **Testing the service** | production-ready means it fails safely | tests for bad uploads (corrupt CSV, ZIP bomb, wrong encoding), sandbox timeouts, LLM outage, resumed jobs |
| **Honest limitations** | reviewers trust projects that state them | README section: supported tasks, data size limits, what it can't fix (e.g. truly missing signal) |
