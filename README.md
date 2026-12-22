# Self-Healing ML Agent

An agent that **detects, diagnoses and repairs data and model failures in a multimodal (image + text + tabular) ML pipeline**, and measures how well it does that on a benchmark of planted faults.

**[Break a pipe on the project site](https://simran-kalkeri.github.io/self-healing-pipeline-agent/)** and watch recorded runs find and mend it.

**The problem it solves:** ML pipelines often fail quietly. Label noise, leaked validation rows, subgroup drift and spurious shortcuts all lower model quality without raising an error. This agent profiles the data and the model, finds what broke, applies a repair it can roll back, checks that the repair actually helped, and escalates to a human when it can't fix the problem. Every claim is measured against a locked test split.

[![ci](https://github.com/simran-kalkeri/self-healing-pipeline-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/simran-kalkeri/self-healing-pipeline-agent/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![OpenCLIP](https://img.shields.io/badge/OpenCLIP-ViT--B--32-6E40C9)

### Results in numbers

| | Result | Source |
|---|---|---|
| Known fault types detected (F1–F8, 13 scenarios) | **13 / 13 (100%)**, each pinned to the right column, input or class | [fault bench](results/fault_bench_detect.md) |
| Held-out faults (U1–U8, never used in development) located | **8 / 8 (100%)**, in all 3 seeds | [benchmark](results/bench_table.md) |
| False alarms on clean data | **0** from the 8 fault tools; **0 of 9** healthy retrained models from the model check ([6 of 9 before a fix](#week-4-faults-the-agent-has-no-tool-for)) | [fault bench](results/fault_bench_detect.md) |
| Broken rows found (faults that change rows) | recall **59–100%**, precision **83–100%** | [fault bench](results/fault_bench_detect.md) |
| Lost test F1 won back on held-out faults (rules policy, 3 seeds) | **26%** (random repairs: 8%) | [benchmark](results/bench_table.md) |
| Lost test F1 won back on known faults (rules policy, 3 seeds) | **17%** (random repairs: 19%) | [benchmark](results/bench_table.md) |
| Runs that ended worse than not repairing | **2 / 66 (3%)** | [benchmark](results/bench_table.md) |
| Clean data changed by mistake | **0 / 3 runs** | [benchmark](results/bench_table.md) |
| Crashed pipeline (renamed column) restored | **3 / 3 seeds** | [benchmark](results/bench_table.md) |

Detection is the strong part. Repair wins back a modest share of the loss, and the LLM policy does not beat the rules; see [Week 5](#week-5-the-benchmark) and the [real-data tests](#tested-on-real-data).

See [BUILD_PLAN.md](BUILD_PLAN.md) for the full design. The previous tabular-only version (v3) is in [`legacy/v3`](legacy/v3) and tagged `v3-tabular`.

---

## Table of Contents

- [Features](#features)
  - [Status](#status)
  - [Week 1: foundation](#week-1-foundation)
  - [Week 2: fault bench and diagnostics](#week-2-fault-bench-and-diagnostics)
  - [Week 3: the agent](#week-3-the-agent)
  - [Week 4: faults the agent has no tool for](#week-4-faults-the-agent-has-no-tool-for)
  - [Week 5: the benchmark](#week-5-the-benchmark)
  - [Week 6: your own data and code](#week-6-your-own-data-and-code)
  - [Week 7: the service](#week-7-the-service)
  - [Week 8: the app](#week-8-the-app)
- [Demo / Screenshots](#demo--screenshots)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Deployment](#deployment)
- [Contributing](#contributing)
- [Roadmap / Future Improvements](#roadmap--future-improvements)
- [License](#license)
- [Contact / Author](#contact--author)

---

## Features

**At a glance**

- A real multimodal benchmark: 37,390 fashion products (image + masked title + tabular attributes), with group-aware, hash-locked splits and a late-fusion MLP that reaches **0.953 test macro-F1**.
- **8 fault families (F1–F8)** injected with ground truth, and **8 diagnostic tools** that catch all **13 fault scenarios** with no false alarms on clean data.
- A **LangGraph repair loop** with 12 typed repair actions, exact rollback, budgets and traces. It restores a crashed pipeline and, on the six damaging known faults, the rule policy wins back **23% of the lost F1** over 3 seeds (46% on average in the first single-seed run).
- A **fault-agnostic layer** (reference profile, `profile_shift`, `error_slices`) that notices and locates faults no tool was written for. When it finds one, the LLM investigates, writes a sandboxed repair, saves a reusable skill, or escalates with an incident report.
- A **264-run benchmark** with 8 held-out faults: every fault is located, but the LLM, rule and random policies are not separable on test F1. See [Week 5](#week-5-the-benchmark).
- Rule, LLM (Groq or self-hosted) and random policies, so the benchmark compares them fairly.
- **Bring your own data and training code**, through a job API or the app: the agent proposes how to read your table, asks before it changes anything, checks your code for leaks by running it in a locked-down container, and returns the repaired data, the changes, a report and the model.

### Status

| Week | Scope | State |
|---|---|---|
| 1 | Data, contract, locked splits, embedding cache, fusion MLP + LightGBM, clean baseline | ✅ done |
| 2 | Fault bench (F1–F8) + diagnostics, measured on the real data | ✅ done |
| 3 | Agent core (LangGraph loop, repairs, rollback, budget, traces) | ✅ done |
| 4 | Unseen faults (profile diff, error slices, generated repairs, skills, escalation) | ✅ done |
| 5 | Full benchmark: held-out faults U1–U8, rules vs LLM vs random, memory ablation | ✅ done |
| 6 | Your own dataset and training code: safe uploads, contract proposal, leak checks, code fixes as diffs | ✅ done |
| 7 | Service: job API, database queue, approval mode, container sandbox, monitoring, Docker Compose | ✅ done |
| 8 | Streamlit app with replayable runs | ✅ done (public hosting is up to you, see [Deployment](#deployment)) |

### Week 1: foundation

- **Dataset:** [Fashion Product Images (Small)](https://huggingface.co/datasets/ashraq/fashion-product-images-small), pinned to a fixed revision. Each item has a product image, a product title (text) and tabular attributes. The target is `articleType`, restricted to the 30 most frequent classes (37,390 items). The class set includes groups that are easy to confuse: casual, sports and formal shoes; heels, flats, sandals and flip-flops; jeans, trousers, track pants and shorts; handbags and clutches.
- **Label words are removed from the titles.** Most titles end with their category ("Puma Men Black **Casual Shoes**"). In a first 12-class version, text alone scored 0.986 macro-F1, so the model was mostly string matching. The contract now removes every category word before any model sees the text ("Puma Men Black"). The model has to combine the image, the brand, colour and style words, and the tabular attributes. The unmasked title is kept as `text_raw`, an excluded column.
- **Contract:** [`shagent/data/contract.yaml`](shagent/data/contract.yaml) declares the target, the modalities, the tabular columns, null limits, and the columns that must never be features (`masterCategory` and `subCategory` are parent categories of the target, so using them would leak the label).
- **Near-duplicates are grouped before splitting.** The catalogue lists some products twice under different ids (same title, a re-saved or slightly re-cropped photo). 3,205 rows belong to such groups. With a plain random split, about 540 train items had a twin in val, so validation was quietly inflated: the leakage fault F5, occurring naturally. Items are matched on equal masked title + difference hash (≤10 bits) + thumbnail correlation (≥0.97), joined with union-find, and every group stays in one split ([`shagent/data/dedup.py`](shagent/data/dedup.py)).
- **Locked splits:** stratified, group-aware 60/20/20 (22,421 / 7,438 / 7,531). The test split's ids are hashed into `splits.lock.json`, and every later run checks the hash. Faults and repairs only ever touch train/val. Test is scored once per run for the final report.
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

### Week 2: fault bench and diagnostics

- **Injectors F1–F8** ([`shagent/faults`](shagent/faults)):
  - F1 label noise: flips within the same parent category, e.g. casual ↔ sports shoes.
  - F2 corrupted images: blur, noise, JPEG artefacts or blank images.
  - F3 missing text or images.
  - F4 class imbalance.
  - F5 val→train leakage: exact and re-saved near-duplicates.
  - F6 distribution shift: an under-sampled subgroup or a colour cast.
  - F7 schema breaks: rename, retype or all-null.
  - F8 spurious shortcuts: leaked label codes, or watermarks on images.

  Each one returns the broken dataset plus ground truth (which rows, columns and classes it changed). None of them ever touches the locked test split.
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
- **Bench** (`python -m shagent.cli bench-detect`) injects each fault into the real data, trains the fusion MLP on the broken data, scores it on the clean test split, and scores the matching diagnostic against the ground truth → [`results/fault_bench_detect.md`](results/fault_bench_detect.md).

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

- **The intended tool catches all 13 faults, and no tool fires on clean data.**
- **The damaging faults are the quiet ones.** Shortcuts (−2.4 pts), subgroup shift (−2.2), label noise (−1.7) and imbalance (−1.1 overall, far more on the 3 starved classes) cost the most, and none of them raise an error. A rename crashes the pipeline outright, which is loud but easy to fix.
- **Some faults barely move test F1 but still matter.** Leakage inflates validation, so model selection and early stopping rely on a misleading score. The other modalities absorb corrupted or missing inputs. Detection is needed because test F1 alone would miss these faults.
- **Side effects are reported honestly.** F2 and F8 tabular also trigger `drift`, and the women-subgroup drop also triggers `class_balance`. The Week 3 agent has to rank these to choose the right repair.
- Colour-cast row recall is 59% because the drift classifier only flags the images it is confident about. The shift itself is found with AUC 1.00.

### Week 3: the agent

A LangGraph loop ([`shagent/agent/graph.py`](shagent/agent/graph.py)) that diagnoses the data, decides on a repair, applies it, measures the result, and keeps or rolls back the change:

```
contract_check ─┬─> diagnose ─> train_eval ─> record ─> validate ─┬─> decide ─> repair ─┐
                └──(contract broken: skip the other tools)──^      └─> final_report      │
      ^─────────────────────────────────────────────────────────────────────────────────┘
```

- **Repairs are pure functions on versions** ([`shagent/repairs`](shagent/repairs)). A `Version` holds the dataset, the effective contract, the training config and sample weights. A repair returns a child version and never mutates its parent, so a rollback is exact. Repairs change **train rows only**. Pipeline-level fixes, such as mapping a renamed column back, apply to every row, as they would to new data. At most 20% of train rows can be dropped in total and no class can be removed, so the agent cannot buy val F1 by deleting hard rows.
- **12 actions with typed params:** `REPAIR_SCHEMA`, `DEDUPLICATE`, `RELABEL_OR_DROP_NOISY`, `DROP_CORRUPT_IMAGES`, `DROP_FEATURE` (blank leaked values, paint out a corner stamp, or drop a column), `MODALITY_DROPOUT_TRAINING`, `CLASS_WEIGHTS`, `RESAMPLE_TRAIN_ONLY`, `IMPORTANCE_REWEIGHT`, `SWITCH_MODEL`, `TUNE_HYPERPARAMETERS`, `STOP`. Week 4 adds `GENERATED_REPAIR` and `ESCALATE`.
- **Every repair is judged in the next loop, against the version it was applied to** (this fixes v3's scoring bugs):
  - success → score += max(Δval F1, 0) + 0.01·finding resolved + 0.05·crash fixed.
  - failure → score −= 0.01 + max(−Δval F1, 0), and the repair is **rolled back**.
  - an action that fails twice is marked ineffective for the run.
  - `DEDUPLICATE` and `REPAIR_SCHEMA` are judged by the finding alone. Removing leaked twins *lowers* the inflated val F1, and a crashed pipeline has no F1.
  - Mitigations (class weights, reweighting, modality dropout) leave the finding firing. They count as success when val F1 does not drop, and the finding is then marked handled.
- **Policies** ([`shagent/agent/policy.py`](shagent/agent/policy.py)):
  - `RulePolicy`: a fixed priority order (schema → leakage → missing modality → image quality → shortcut → labels → drift → balance) and a playbook of actions per finding. This is the baseline the LLM must beat.
  - `LLMPolicy`: reads only the compact `DiagnosticReport` JSON, the step history and the action scores, and returns a Pydantic `Decision` (diagnosis, cited evidence, action, params, confidence). An invalid answer is retried once with the error, and then the rules take over. A guardrail forces the schema fix first, and responses are cached by prompt hash. It uses Groq (`openai/gpt-oss-120b` by default, or any OpenAI-compatible server, temperature 0) via `GROQ_API_KEY`.
  - `RandomPolicy`: a random valid action per step (benchmark baseline).
- **Stop conditions:** `HEALTHY` (no open findings), `NOTHING_LEFT` (every known repair tried), `STAGNATION` (3 steps without success), `POLICY_STOP`, `MAX_STEPS`, and LLM-call / token / wall-time budgets.
- **Traces:** each node writes a line to `runs/<id>/trace.jsonl`, and each run writes `report.json` and `report.md`. The locked test split is scored once, at the end, for the initial and the final version.

**Heal bench** (`python -m shagent.cli heal`, rule policy, seed 42) → [`results/heal_bench_rules.md`](results/heal_bench_rules.md). Recovery is the share of the lost test macro-F1 won back. It is shown only when the fault cost at least 0.005:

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

- **On the six faults that cost F1, the rule agent wins back 46% on average, and it restores the crashed pipeline.** It never ends more than 0.003 below the broken model (seed noise), and on clean data it changes nothing.
- **Rollback catches bad repairs.** In the first run, removing watermarked photos lost real image signal. The agent measured −0.005 val F1, rolled it back twice and stopped. Painting the stamp out instead keeps the photo and recovers 74%.
- **Weak spots, stated plainly:** label noise is found well (80% recall) but only 12% of the loss comes back, because some relabels are wrong. The women-subgroup drop and the all-null column lose signal that reweighting cannot recreate. These are where an LLM choosing params (or a stricter drop), and Week 4's error-slice analysis, have to do better.
- The LLM policy is implemented and tested with a scripted model. Its real-data run, against these rule-based numbers and a random baseline, is part of the Week 5 benchmark.

### Week 4: faults the agent has no tool for

The eight diagnostics only find the faults they were written for. Week 4 adds a layer that knows nothing about specific faults: it compares the data and the model against a **reference profile** of the clean pipeline. When something changed that no known tool explains, the agent investigates, writes a repair in a sandbox, or escalates to a human.

- **Per-row view** ([`shagent/generic/view.py`](shagent/generic/view.py)): every row is turned into fault-agnostic features:
  - the tabular columns.
  - text length, digit, upper-case, non-ASCII and out-of-vocabulary rates.
  - image brightness, colour, saturation, sharpness, blockiness, corner and size statistics.
- **Reference profile** (`python -m shagent.cli profile`, [`shagent/generic/reference.py`](shagent/generic/reference.py)) stores, from the clean data:
  - category shares, numeric quantiles, and embedding samples and clusters.
  - the clean model's per-slice val error rate, label-suspect rate, per-class F1 and calibration.
- **Two generic signals** ([`shagent/generic/signals.py`](shagent/generic/signals.py)):
  - `profile_shift` runs before training. Per split and column it checks PSI, new category values, null rate, values outside the reference range, a KS test, and a domain classifier on the embeddings. It names the columns and the rows that changed.
  - `error_slices` runs after training. It looks for slices where val error or the train label-suspect rate grew **beyond the overall change**, for classes whose F1 dropped, and for worse calibration. Slices are categories, numeric bins and embedding clusters.
- **Explained or not:** a generic signal on a column covered by a known finding is treated as a side effect of that fault. That holds only while the known finding still has repairs to try, or after one of them fixed it. A mitigation such as reweighting explains only *shape* changes (PSI, KS, AUC), not new values, nulls or out-of-range values. Anything left over is an unknown fault.
- **Investigation** ([`shagent/agent/investigate.py`](shagent/agent/investigate.py)) runs in two rounds:
  - The LLM proposes 1–3 hypotheses, each with a test. The tests use read-only tools (`compare`, `error_rate`, `value_counts`, `crosstab`, `sample_rows`) with values scrubbed of PII, and they are run.
  - The LLM reads the results and returns a verdict per hypothesis, a diagnosis and an action: `GENERATED_REPAIR` or `ESCALATE`.
- **Generated repairs in a sandbox** ([`shagent/repairs/sandbox.py`](shagent/repairs/sandbox.py), [`generated.py`](shagent/repairs/generated.py)):
  - The code is checked against an AST allow-list. Only pandas, numpy, re, math, datetime and PIL can be imported. `open`, `eval`, `exec`, `getattr`, dunder access, the libraries' own file readers and writers, and the modules they re-export (such as `pd.io`) are refused by name.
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

- **No false alarm on clean data at seed 42, and every dev fault is noticed and located.** This includes D1 and D5, which no known tool fires on. The generic layer also notices and locates 9 of the 10 known-fault variants. The exception is F5 (val→train leak), which copies real rows and so changes no distribution. That is exactly why the dedicated leakage tool exists.
- **Other seeds did raise false alarms; this is fixed.** The reference held one healthy model, so a healthy model trained with another seed looked worse on small slices (mostly `label=Tops`). In the Week 5 benchmark this called a person on clean data at seeds 43 and 44. `profile` now also trains four more healthy models (seeds 101–104), and `error_slices` reports only what is worse than all of them. On clean data with seeds 42–50, false alarms went from 6 of 9 to 0 of 9. Eight fault runs repeated with the fix (F1, F4, F6, F8, U5, U6 at seed 43; F6, U5 at seed 44) are all still caught. Run `profile` again to get the new reference.
- **Without an LLM, the right outcome is to escalate, and the agent does.** It writes an incident report and makes no harmful change. On D4 the drift tool also fires, so the rules first try reweighting (test F1 0.954 → 0.951, within seed noise). Reweighting cannot explain new category values, so the agent still escalates.
- **The LLM investigation and generated repairs** are tested here with a scripted model only. Week 5 measures them with a real one.
- **Sandbox limits:** an AST allow-list plus a separate process is a safety net, not isolation. A container with no network access comes with the Week 7 service.

### Week 5: the benchmark

22 scenarios (clean, 13 known-fault variants, and 8 **held-out** faults U1–U8 that were never used to develop or tune the agent) × 4 policies × 3 seeds = **264 runs**. Every run starts with an empty memory and skill library. All of them ran on one Linux CPU server. Full tables: [`results/bench_table.md`](results/bench_table.md); one JSON per run: [`results/bench/raw`](results/bench/raw).

- `random`: a random valid repair at each step. `rules`: the fixed playbook. `llm`: the LLM policy. `llm_nomem`: the same without step history and action scores.
- **The LLM is `gpt-oss:20b`, self-hosted with Ollama.** The hosted `gpt-oss-120b` allowed 100 requests a day on the free tier, far too few. A larger model may do better; that is not measured.

| Policy | Known faults: loss won back | gain per run [95%] | Unseen faults: loss won back | gain per run [95%] | Runs ending worse | Clean data changed |
|---|---|---|---|---|---|---|
| random | 19% | +0.0019 [+0.0001, +0.0039] | 8% | +0.0012 [−0.0009, +0.0035] | 4 / 66 | 2 / 3 |
| rules | 17% | +0.0017 [−0.0003, +0.0038] | 26% | +0.0039 [−0.0006, +0.0115] | **2 / 66** | **0 / 3** |
| llm_nomem | 16% | +0.0016 [+0.0000, +0.0035] | 24% | +0.0036 [−0.0017, +0.0123] | 6 / 66 | 1 / 3 |
| llm | 19% | +0.0018 [−0.0001, +0.0040] | 24% | +0.0036 [−0.0010, +0.0114] | 4 / 66 | 1 / 3 |

"Loss won back" is total test F1 regained ÷ total F1 lost. "Ending worse" means more than 0.005 below the broken model. The column-rename crash has no broken score, so it is left out; every policy restored it in all 3 seeds.

![Recovery by fault and policy](results/bench_recovery.svg)

What this shows:

- **No policy clearly beats another on test F1.** The LLM ties with the rules on both known and unseen faults, and neither is separable from random repairs. Every interval on the differences includes zero.
- **What the agent buys here is safety, not F1.** The rules never touched clean data and ended worse in the fewest runs. Random repairs changed clean data in 2 of 3 seeds.
- **Most of the unseen-fault gain comes from one fault.** U6 (shifted class ids) costs the most, and the known label-noise repair handles it. Without U6 the gain on unseen faults is about zero for every policy.
- **Most faults cost little to begin with.** Only 8 of the 21 cost 0.01 F1 or more on average, and clean F1 itself varies by 0.007 between seeds. The model absorbs most tabular and text damage through the image. Three seeds cannot resolve effects this small.
- **Detection is the strong part.** The first diagnosis pointed at the right columns or classes for all 21 faults in all 3 seeds, including the 8 unseen ones. Knowing *where* did not translate into knowing *what to do*.
- **The LLM wrote few usable repairs:** 29 attempts, 5 kept. The rest failed on columns that do not exist, matched no rows or broke the output checks, and were discarded. 65 of 345 LLM decisions (19%) were invalid and fell back to the rules.

#### Case studies

1. **U2, two columns swapped in half the rows (success on the data, mixed on F1).** The LLM saw season names in `baseColour`, tested the swap hypothesis and wrote code that swapped the columns back on the 11,210 flagged rows. This happened in seeds 43 and 44, with and without memory. Test F1 went 0.948 → 0.950 in seed 43, but 0.953 → 0.946 in seed 44.
2. **Why a correct repair can still lose F1.** In both U2 runs the agent had first kept `IMPORTANCE_REWEIGHT`, computed from the *broken* columns. After the columns were repaired, those weights stayed. The same thing happened on dev fault D4. This is the likely cause of the drop, not a proven one; the fix would be to re-test earlier mitigations after a root-cause repair. The agent was not changed after seeing held-out results.
3. **U1, years written with two digits (failure).** In seed 43 the LLM dropped the `year` column instead of decoding `15` to `2015`. The signal disappeared, the agent reported `HEALTHY`, and test F1 fell 0.953 → 0.948. `HEALTHY` means "no open findings", not "as good as before".
4. **U6, shifted class ids (success).** The relabelling repair relabelled 3,486 rows and dropped 2,826 in seed 43: test F1 0.858 → 0.913.

**Limits:** three seeds, one dataset, one small LLM, one severity per fault. Repairs that depend on label confidence are sensitive to floating-point differences: the same F1-fault run ended at 0.935 on a Windows laptop and 0.939 on the server, so numbers from different machines should not be mixed.

### Week 6: your own data and code

Upload a table (CSV, TSV or Parquet) and, if you have them, a ZIP of images, a holdout table and your training file.

1. **Safe reading.** Size, row, column and compression limits; no paths that leave the folder, no links; every image must decode; files are stored under names the service picks. A bad upload gives a message you can act on and leaves nothing behind.
2. **A proposed contract.** The agent guesses the label, the feature types, the text and image columns, and leaves out ids, constants, dates and columns that give the label away, with the reason for each. Nothing runs until you confirm or edit it.
3. **A locked test split.** Your holdout table, the latest rows if you split by time, or a stratified sample. Duplicate rows stay on the same side.
4. **The repair loop** from Weeks 3–4, in one of three modes: ask before every change (default), repair on its own, or only report.

**Training code** is a file `user_pipeline.py` with three functions:

```python
def preprocess(df, fit, state): ...   # -> (df, state); learn statistics only when fit is True
def train(train_df, val_df, config): ...   # -> model
def predict(model, df): ...   # -> class probabilities, columns in the order of config["classes"]
```

It is checked by behaviour, not by reading it. For example, the runner transforms half of the validation rows on their own: if a row comes out differently, `preprocess` uses statistics of the evaluation data. It also catches state refitted on evaluation rows, features built from the label, features equal to the label, lost rows, crashes and malformed predictions. The real test labels never enter the sandbox. With an LLM enabled, the agent proposes a fix as a diff; you only see it if the fixed file passes every check, and it is only used if you accept it.

You get a ZIP: repaired data, a cell-by-cell list of changes, the contract, the report, the full trace, the model and the code diff.

#### Tested on real data

Two datasets the agent was not built on, run locally through the same job code the service uses (rules policy, approving every request):

| Dataset | What happened |
|---|---|
| Network traffic, 97,094 rows, 15 apps, tabular only | Given the label column, set the column types right, left out the row-number column (it gives the row order away) and reported that one app has 80% of the rows. No repair was needed and none was made. |
| Book covers by genre, 900 books, cover image + title + numbers ([dataset](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre), CC BY-NC 4.0) | Given the label column, found the image and text columns and left out ids, hashes and author names. Test macro-F1 0.676 → 0.687 (about 2 of 180 books, within noise). |

**Recovery from wrong labels** (24% of the training genres changed, same 180 test books, 4 seeds):

| | Test macro-F1 |
|---|---|
| Correct labels | 0.627 ± 0.021 |
| Wrong labels | 0.567 ± 0.010 |
| Wrong labels, repaired by the agent | 0.567 ± 0.009 |

**Recovered: 0%.** The label check fired in every run but could not tell which labels were wrong: only about a third of the rows it removed were actually mislabelled (24% would be chance). Its confidence comes from a model that is itself only about 60% accurate. When a repair hurt validation, the agent rolled it back, so it never made the data worse. The same test on a sample of the network data gave no usable number: there, wrong labels did not lower the score at all (0.484 vs 0.486 over 4 seeds).

These runs found three problems, now fixed: row-number columns used as features, uneven classes not mentioned, and images reported missing for tables that never had any.

**Limits.** Classification only (binary and multiclass); no regression, multilabel, detection or whole notebooks. Your own data has no ground truth, so the report can show that a score changed, not that every problem was found. The thresholds were set on the fashion data and may be too strict or too loose on yours.

### Week 7: the service

```mermaid
flowchart LR
    U[Browser / client] --> A[Streamlit app]
    U --> B[FastAPI]
    A --> B
    B --> D[(Postgres: jobs, queue, audit log)]
    B --> F[(Storage volume)]
    W[Worker] --> D
    W --> F
    W --> S[Sandbox container per call: no network, read-only, limited]
    W -. column names, statistics .-> L[LLM, optional]
```

- **Approval and recovery.** Every decision is written to a journal before it is applied. A job that waits for you, or whose worker died, is run again from the start with the recorded decisions, which gives the same result because the loop is deterministic. A job that kills its worker three times is marked failed.
- **Isolation.** Uploaded code and generated repairs run in a new container per call: no network, read-only root, an unprivileged user, no capabilities, and memory, CPU, process and time limits. Files go in and out as a stream, so no host folder is mounted. Without Docker the service refuses to run untrusted code. Escape attempts and limits are tested in CI.
- **Access.** API keys are stored hashed, checked before the upload is read, and users only see their own jobs. Request rate, upload size and unfinished jobs are limited.
- **Privacy.** With the LLM off (default) nothing leaves the service. With it on, column names, category values, statistics and your training file are sent; example rows only if you allow it, with e-mail addresses and phone numbers removed. Deleting a job deletes its files; everything expires after 7 days.
- **Monitoring.** A finished job can become the reference for later batches: post a new batch and get back which columns moved. `/metrics` gives job counts, worker time and tokens.

**Two simplifications compared with the plan.** The queue is a database table instead of Redis, and files live on a shared volume instead of object storage. That is one system less to run and keep consistent, and it is enough for a few workers on one machine. Several machines would need object storage.

**Known risk.** The worker needs the Docker socket to start sandbox containers, which makes it as powerful as root on its host. It has no open port and the API does not have the socket, but a public deployment should give the worker its own machine or a rootless Docker daemon.

### Week 8: the app

[`app/streamlit_app.py`](app/streamlit_app.py) has three tabs: **Watch a run** replays eight recorded benchmark runs step by step, including ones that fail; **Benchmark** shows the full results; **Your data** is a front end for the service (upload, confirm, approve, download).

## Demo / Screenshots

![The app replaying a recorded run](docs/app.jpg)

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py     # replays and benchmark; needs no key, data or model
```

![Recovery per fault and policy](results/bench_recovery.svg)

Reports behind the numbers:

- [`results/baseline_clean.md`](results/baseline_clean.md): clean baselines
- [`results/fault_bench_detect.md`](results/fault_bench_detect.md): detection on F1–F8
- [`results/heal_bench_rules.md`](results/heal_bench_rules.md): repairs by the rule agent
- [`results/unknown_bench.md`](results/unknown_bench.md): fault-agnostic detection on D1–D5 and F1–F8
- [`results/bench_table.md`](results/bench_table.md): the full benchmark, 22 scenarios × 4 policies × 3 seeds

Each agent run also writes `runs/<id>/report.md`, `trace.jsonl` and, on escalation, `incident.md`.

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit (`app/`); the v3 UI lives in `legacy/v3` |
| **Backend** | Python 3.11+ CLI package `shagent`; LangGraph for the agent loop; Pydantic for typed decisions and reports; FastAPI and SQLAlchemy for the service |
| **ML / AI** | PyTorch (late-fusion MLP), LightGBM, scikit-learn, open_clip (`ViT-B-32`, `laion2b_s34b_b79k`), Pillow; Groq `openai/gpt-oss-120b` (default) or a self-hosted OpenAI-compatible model for the LLM policy and investigation |
| **Database** | Service: Postgres (Docker Compose) or SQLite. Benchmark data is stored in Parquet (pandas + pyarrow) under `data/`, with a content-addressed embedding cache and the Hugging Face Hub as the dataset source |
| **Tools & DevOps** | GitHub Actions CI (ruff + pytest on Python 3.12, CPU torch), Docker Compose, pytest, ruff, setuptools |

## Project Structure

```
self-healing-pipeline-agent/
├── shagent/
│   ├── config.py            # paths, pinned dataset revision, embedding model
│   ├── data/                # contract.yaml, download, prepare, dedup, masking, locked splits
│   ├── features/            # content-addressed cache, CLIP embedder, tabular encoder, feature sets
│   ├── models/              # fusion MLP, LightGBM, metrics
│   ├── faults/              # F1–F8 injectors with ground truth, dev faults D1–D5, held-out U1–U8
│   ├── diagnostics/         # one detection tool per fault family
│   ├── generic/             # per-row view, reference profile, profile_shift / error_slices
│   ├── repairs/             # versioned pipeline state, 14 repair actions, sandbox, generated repairs
│   ├── agent/               # LangGraph loop, policies, LLM client, investigation, skills, incidents, traces
│   ├── uploads/             # safe reading, contract proposal, locked split, user-code checks, job bundle
│   ├── service/             # FastAPI app, database queue, worker, API key admin
│   ├── fault_bench.py       # inject → embed → diagnose → train → score
│   ├── heal_bench.py        # inject → agent repairs → score on the locked test split
│   ├── unknown_bench.py     # clean + D1–D5 + F1–F8: do the generic signals notice and locate it?
│   ├── benchmark.py         # 22 scenarios × 4 policies × seeds, tables and chart
│   ├── baseline.py          # clean baselines and report
│   └── cli.py               # `python -m shagent.cli <command>`
├── app/                     # Streamlit app and the recorded runs it replays
├── docker/                  # sandbox and app images, end-to-end check
├── Dockerfile, docker-compose.yml   # API, worker, Postgres, app
├── site/                    # project page; build_data.py fills it from the committed runs
├── tests/                   # synthetic fixtures (tests/world.py), no network
├── results/                 # committed baseline, detection, heal, unknown and full benchmark numbers
├── legacy/v3/               # previous tabular-only version (LangGraph + Groq, Streamlit UI)
├── .github/workflows/ci.yml # lint, tests, container and full-stack checks
├── BUILD_PLAN.md            # full v4 design and milestones
└── pyproject.toml           # package metadata, dependencies, ruff/pytest config
```

Generated at runtime (git-ignored): `data/raw/`, `data/processed/`, `data/cache/`, `runs/`.

## Installation & Setup

### Prerequisites

- Python **3.11 or 3.12**
- No GPU needed: everything runs on CPU. The first embedding pass over ~30k images takes a while, and after that it's cached.
- A Groq API key, only for the LLM policy and investigation (`--policy llm`)

### Install

```bash
git clone https://github.com/simran-kalkeri/self-healing-pipeline-agent.git
cd self-healing-pipeline-agent

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Only for `--policy llm` | Read from the environment or a local `.env` file (git-ignored) |
| `GROQ_MODEL` | No | Model name (default `openai/gpt-oss-120b`) |
| `LLM_BASE_URL`, `LLM_API_KEY` | No | Use another OpenAI-compatible server, for example `http://127.0.0.1:11434/v1`. The Groq key is never sent to it |
| `SHAGENT_DATA_DIR` | No | Overrides the data directory (default `./data`) |
| `SHAGENT_SANDBOX` | No | `docker`, `process` or `off`: how untrusted code runs. The service picks `docker` or, without it, `off`. `process` is not isolation, use it only for your own code |
| `POSTGRES_PASSWORD` | Docker Compose | Any long random string, see [`.env.example`](.env.example) |
| `DATABASE_URL`, `SHAGENT_STORAGE` | No | Service database (default: SQLite in the storage folder) and storage folder |
| `SHAGENT_MAX_ACTIVE_JOBS`, `SHAGENT_RATE_LIMIT`, `SHAGENT_RETENTION_DAYS` | No | Service limits (defaults 3 jobs, 120 requests/minute, 7 days) |

### Run locally

```bash
python -m shagent.cli all          # download → prepare → split → embed → baseline
```

## Usage

Individual commands:

| Command | What it does |
|---|---|
| `download` | Fetch the pinned Hugging Face dataset |
| `prepare` | Build `items.parquet` (masking, contract) |
| `split` | Group-aware, stratified, hash-locked splits |
| `embed` | CLIP image/text embeddings into the content-addressed cache |
| `baseline` | Clean baselines → `results/baseline_clean.md` |
| `all` | All of the above, in order |
| `bench-detect` | Fault bench F1–F8 → `results/fault_bench_detect.md` |
| `heal` | Agent repairs on each fault → `results/heal_bench_rules.md` |
| `profile` | Build the clean reference profile |
| `bench-unknown` | Fault-agnostic bench → `results/unknown_bench.md` |
| `bench` | Full benchmark, resumable, one file per run in `results/bench/raw` |
| `bench-report` | Build `results/bench_table.md` and the chart from those runs |

Shared options: `--policy rules|llm|random`, `--max-steps 6`, `--only F1 F7`, `--no-train` (bench-detect: detection only), `--models mlp lgbm`, `--seeds 42 43 44`, `--batch-size 64`.

Examples:

```bash
python -m shagent.cli bench-detect --only F1 F7
python -m shagent.cli heal --policy rules --max-steps 6
python -m shagent.cli heal --policy llm          # needs GROQ_API_KEY
python -m shagent.cli profile
python -m shagent.cli bench-unknown
python -m shagent.cli bench --policies random rules llm_nomem llm --seeds 42 43 44
```

## API Documentation

Interactive docs are at `/docs` when the service runs. Every other route needs an `X-API-Key` header.

| Route | What it does |
|---|---|
| `POST /jobs` | Upload `table` and optionally `images`, `holdout`, `code`, `target`, `monitor_id`. Returns a proposed contract |
| `POST /jobs/{id}/start` | Confirm or edit the contract; `mode` is `approve`, `auto` or `report`; `use_llm`, `share_rows`, `max_steps` |
| `GET /jobs`, `GET /jobs/{id}` | Status, the pending question, the result |
| `POST /jobs/{id}/answer` | `{"approved": true}` or `false` for the pending repair or code fix |
| `GET /jobs/{id}/events` | Live trace (server-sent events) |
| `GET /jobs/{id}/report`, `/artifacts`, `/audit` | Report, ZIP, who did what |
| `POST /jobs/{id}/cancel`, `DELETE /jobs/{id}` | Stop; delete the job and its files |
| `POST /monitors`, `POST /monitors/{id}/batches` | Use a finished job as reference; compare a new batch with it |
| `GET /health`, `GET /metrics` | Liveness; Prometheus-style numbers (admin key) |

```bash
curl -H "X-API-Key: $KEY" -F table=@data.csv -F target=label http://127.0.0.1:8000/jobs
```

## Testing

```bash
pytest -q        # tests use a tiny synthetic dataset, no network, no CLIP download
ruff check .     # lint (same as CI)
```

The suite (`tests/`) covers data handling and masking, fault injectors, features, models, the generic signals and the agent loop. That includes the LLM policy and investigation, driven by a scripted model, hostile uploads, leaking user code, sandbox timeouts, LLM outages, and approved, rejected, cancelled and resumed jobs. The container tests need Docker and are skipped without it. CI runs both commands on every push to `main` and on every pull request.

## Deployment

**The full service**, on a machine with Docker:

```bash
cp .env.example .env                      # set POSTGRES_PASSWORD; GROQ_API_KEY is optional
docker compose --profile build-only build # API/worker, app and sandbox images
docker compose up -d --wait
docker compose exec api python -m shagent.service.admin add-user me    # prints your key once
```

The app is then on http://127.0.0.1:8501 and the API on http://127.0.0.1:8000. Both listen on this machine only; put a reverse proxy with TLS in front to publish them, and read the known risk in [Week 7](#week-7-the-service) first. On Linux, also set `DOCKER_GID` in `.env`. CI builds these images and runs [`docker/smoke.py`](docker/smoke.py) against them on every push.

**Without Docker**, for trying it out: `pip install -e ".[service,app]"`, then run `uvicorn --factory shagent.service.api:create_app` and `python -m shagent.service.worker` in two terminals. Uploaded code is refused in this setup.

**The public demo** (replays and benchmark only): on [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repository with the main file `app/streamlit_app.py`. It needs no secrets.

## Contributing

Contributions and issues are welcome.

1. Fork the repo and create a branch: `git checkout -b feature/my-change`.
2. Install with `pip install -e ".[dev]"`.
3. Keep `ruff check .` and `pytest -q` green. New tests should use the synthetic fixtures in `tests/` and need no network.
4. Never let a fault or repair touch the locked test split, and never commit data, `.env` or `runs/`.
5. Open a pull request describing the change and, for benchmark-affecting changes, the before/after numbers. CI must pass before merge.

## Roadmap / Future Improvements

From [BUILD_PLAN.md](BUILD_PLAN.md) and the open items above:

- Re-run the full benchmark with the false-alarm fix (Week 4) and the stale-weights fix. The published numbers predate both. Since Week 6 the agent removes sample weights once a later repair makes them unnecessary (see the Week 5 case studies). It was checked on one practice fault only (D4: test F1 0.9489 before the fix, 0.9498 after, still not above the 0.9536 of doing nothing).
- Benchmark a larger LLM, more seeds and several severities per fault.
- Improve the weak spots (rules policy, 3 seeds): label-noise recovery (21%), all-null columns (5%) and subgroup shift (−2%).
- Regression, multilabel and object detection; fitted scikit-learn pipelines as input.
- Object storage and more than one worker machine; a worker without the Docker socket.
- Calibrate the detection thresholds on more datasets than the fashion one.

## License

No license has been chosen for this project yet, so all rights are reserved by the author. Open an issue if you'd like to use it.

**Data license:** the dataset is a mirror of the Kaggle "Fashion Product Images" dataset. Check its license on the source page before redistributing. This repo only commits code and result numbers, never the data.

## Contact / Author

**Simran Kalkeri**
- GitHub: [@simran-kalkeri](https://github.com/simran-kalkeri)
- LinkedIn: [simran-kalkeri](https://www.linkedin.com/in/simran-kalkeri/)
