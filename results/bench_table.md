# Benchmark: recovery of lost test macro-F1

Seeds 42, 43, 44. Recovery = (F1 after − F1 broken) / (F1 clean − F1 broken) on the locked clean test split, mean ± std (points) over seeds; only when the fault costs ≥ 0.005 F1 (cells say so when some seeds did not). ⚠ = at least one run ended worse than the broken model. *Seen* faults are the families the diagnostics were written for; *unseen* (U1–U8) are held out: never used to develop or tune the agent.

| Scenario | Test F1 broken (no fix) | random | rules | llm_nomem | llm |
|---|---|---|---|---|---|
| **clean** |  | | | | |
| clean | 0.9530 | no loss (-0.002) | no loss (+0.000) | no loss (-0.004) | no loss (-0.002) |
| **seen** |  | | | | |
| F1 label noise 20% | 0.9325 | -5% ± 23 ⚠ | 21% ± 15 | -2% ± 24 ⚠ | 21% ± 15 |
| F2 corrupt images 25% | 0.9502 | 42% (1 of 3 seeds) | -27% (1 of 3 seeds) | -27% (1 of 3 seeds) | -27% (1 of 3 seeds) |
| F3 missing text 40% | 0.9488 | 56% (1 of 3 seeds) | 0% (1 of 3 seeds) | 0% (1 of 3 seeds) | 57% (1 of 3 seeds) |
| F3 missing image 30% | 0.9498 | 0% (1 of 3 seeds) | -20% (1 of 3 seeds) ⚠ | -20% (1 of 3 seeds) ⚠ | -44% (1 of 3 seeds) ⚠ |
| F4 3 classes at 5% | 0.9381 | 44% ± 25 | 33% ± 39 | 44% ± 32 | 37% ± 36 |
| F5 val->train leak 10% | 0.9529 | no loss (-0.002) | no loss (+0.000) | no loss (+0.000) | no loss (+0.000) |
| F6 drop 90% of women (train) | 0.9335 | 2% ± 13 | -2% ± 16 | 1% ± 15 | 4% ± 12 |
| F6 colour cast 30% (train) | 0.9507 | 29% (1 of 3 seeds) | 16% (1 of 3 seeds) | 16% (1 of 3 seeds) | 16% (1 of 3 seeds) |
| F7 column renamed | crash | 100% (1 of 3 seeds) | restored | restored | restored |
| F7 year as text | 0.9516 | no loss (-0.001) | no loss (+0.000) | no loss (+0.000) | no loss (+0.000) |
| F7 usage all null | 0.9402 | 11% ± 18 | 5% ± 22 | 12% ± 26 | 5% ± 22 |
| F8 leaked usage codes | 0.9302 | 45% ± 61 | 44% ± 24 | 44% ± 24 | 44% ± 24 |
| F8 watermark 6 classes | 0.9395 | 43% ± 4 | 41% ± 46 | 25% ± 44 | 41% ± 46 |
| **unseen** |  | | | | |
| U1 year in two digits 50% | 0.9518 | -49% (1 of 3 seeds) | 0% (1 of 3 seeds) | -84% (1 of 3 seeds) | 0% (1 of 3 seeds) |
| U2 baseColour/season swapped 50% | 0.9512 | no loss (+0.002) | no loss (-0.001) | no loss (-0.002) | no loss (-0.002) |
| U3 RGB/BGR swap 30% | 0.9529 | no loss (-0.001) | no loss (-0.002) | no loss (-0.002) | no loss (-0.002) |
| U4 one class's titles in Spanish | 0.9316 | 33% ± 12 | 15% ± 14 | 24% ± 8 | 13% ± 14 |
| U5 conflicting duplicates 10% | 0.9452 | 8% ± 44 (2 of 3 seeds) | 0% ± 0 (2 of 3 seeds) | 0% ± 0 (2 of 3 seeds) | 0% ± 0 (2 of 3 seeds) |
| U6 shifted class ids 30% | 0.8711 | 6% ± 10 | 34% ± 23 | 37% ± 27 | 34% ± 23 |
| U7 year offset +5 50% | 0.9518 | no loss (-0.001) | no loss (+0.000) | no loss (-0.002) | no loss (+0.001) |
| U8 placeholder titles 30% | 0.9481 | 37% (1 of 3 seeds) | 22% (1 of 3 seeds) | 22% (1 of 3 seeds) | 22% (1 of 3 seeds) |

## Seen vs unseen

Pooled recovery = total F1 won back / total F1 lost over all runs. Gain = mean change in test F1 per run, with a 95% bootstrap interval over faults.

| Policy | Seen: pooled recovery | Seen: gain | Unseen: pooled recovery | Unseen: gain | Runs worse than broken | Clean data changed | LLM calls / run | Tokens / run | Minutes / run |
|---|---|---|---|---|---|---|---|---|---|
| random | 19% | +0.0019 [+0.0001, +0.0039] | 8% | +0.0012 [-0.0009, +0.0035] | 4 / 66 | 2 / 3 | 0.0 | 0 | 3.0 |
| rules | 17% | +0.0017 [-0.0003, +0.0038] | 26% | +0.0039 [-0.0006, +0.0115] | 2 / 66 | 0 / 3 | 0.0 | 0 | 1.8 |
| llm_nomem | 16% | +0.0016 [+0.0000, +0.0035] | 24% | +0.0036 [-0.0017, +0.0123] | 6 / 66 | 1 / 3 | 4.2 | 8708 | 2.7 |
| llm | 19% | +0.0018 [-0.0001, +0.0040] | 24% | +0.0036 [-0.0010, +0.0114] | 4 / 66 | 1 / 3 | 3.8 | 7536 | 2.6 |

LLM decisions that fell back to the rules (invalid answer or outage): 65.

## Detection (first diagnosis, seed 42)

| Scenario | Tools that fired | Right tool | Located | Row recall | Row precision |
|---|---|---|---|---|---|
| F1 label noise 20% | error_slices, label_issues | yes | yes | 80% | 83% |
| F2 corrupt images 25% | drift, image_quality, profile_shift | yes | yes | 92% | 97% |
| F3 missing text 40% | error_slices, missing_modality, profile_shift | yes | yes | 100% | 100% |
| F3 missing image 30% | error_slices, missing_modality, profile_shift | yes | yes | 100% | 100% |
| F4 3 classes at 5% | class_balance, error_slices, profile_shift | yes | yes | 0% | — |
| F5 val->train leak 10% | leakage | yes | yes | 96% | 100% |
| F6 drop 90% of women (train) | class_balance, drift, error_slices, profile_shift | yes | yes | 0% | — |
| F6 colour cast 30% (train) | drift, profile_shift | yes | yes | 59% | 100% |
| F7 column renamed | schema_check | yes | yes | 0% | — |
| F7 year as text | schema_check | yes | yes | 0% | — |
| F7 usage all null | schema_check | yes | yes | 0% | — |
| F8 leaked usage codes | drift, error_slices, profile_shift, shortcut | yes | yes | 100% | 100% |
| F8 watermark 6 classes | error_slices, profile_shift, shortcut | yes | yes | 100% | 100% |
| U1 year in two digits 50% | drift, profile_shift | — | yes | 100% | 100% |
| U2 baseColour/season swapped 50% | drift, profile_shift | — | yes | 100% | 100% |
| U3 RGB/BGR swap 30% | drift, error_slices, profile_shift | — | yes | 0% | 0% |
| U4 one class's titles in Spanish | drift, error_slices, profile_shift | — | yes | 82% | 65% |
| U5 conflicting duplicates 10% | error_slices | — | yes | 0% | 0% |
| U6 shifted class ids 30% | error_slices, label_issues, profile_shift | — | yes | 35% | 72% |
| U7 year offset +5 50% | drift, profile_shift | — | yes | 25% | 100% |
| U8 placeholder titles 30% | drift, error_slices, profile_shift | — | yes | 100% | 88% |
