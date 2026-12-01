# Unknown-fault bench: fault-agnostic detection

Seed 42. The reference profile is the clean dataset and the model trained on it. *Known tools*: the eight fault-specific diagnostics. *Generic*: `profile_shift` (data vs reference) and `error_slices` (model behaviour vs reference, per slice). *Located*: a generic signal names the column/modality or slice where the fault is.

| Scenario | Known tools that fire | profile_shift | error_slices | Located | Agent (rules, no LLM) |
|---|---|---|---|---|---|
| clean | none | **no**  | **no**  | — | — |
| D1 dark photos (usage=Sports) | none | yes image | **no**  | yes | ESCALATED, incident report |
| D2 stale default year 40% | drift | yes year | **no**  | yes | ESCALATED, incident report |
| D3 truncated titles (gender=Women) | drift | yes text | yes label | yes | ESCALATED, incident report |
| D4 season re-coded 60% | drift | yes season | yes label | yes | ESCALATED, incident report, kept IMPORTANCE_REWEIGHT |
| D5 label noise in season=Winter | none | **no**  | yes baseColour, label, season, year | yes | ESCALATED, incident report |
| F1 label noise 20% | label_issues | **no**  | yes label | yes | — |
| F2 corrupt images 25% | image_quality, drift | yes image | **no**  | yes | — |
| F3 missing text 40% | missing_modality | yes text | yes label | yes | — |
| F4 3 classes at 5% | class_balance | yes label | yes baseColour, embedding cluster 2, label | yes | — |
| F5 val->train leak 10% | leakage | **no**  | **no**  | **no** | — |
| F6 drop 90% of women | class_balance, drift | yes gender, image, label, text | yes label | yes | — |
| F6 colour cast 30% | drift | yes image | **no**  | yes | — |
| F7 year as text | schema_check | yes year | **no**  | yes | — |
| F8 leaked usage codes | drift, shortcut | yes usage | yes label | yes | — |
| F8 watermark 6 classes | shortcut | yes image | yes label | yes | — |

## What the generic signals said

- **clean**: shift: matches the reference; slices: model behaves like the reference
- **D1 dark photos (usage=Sports)**: shift: train image_sharpness: distribution (KS) [6.467545509338379, 7.7166266441345215, 8.467256546020508] -> [6.004, 7.631, 8.449]; train image_b: values outside the reference range [148.244, 250.596] -> 0.117; train image_g: values outside the reference range [155.731, 250.648] -> 0.117; train image_brightness: values outside the reference range [158.343, 250.392] -> 0.117; slices: model behaves like the reference
- **D2 stale default year 40%**: shift: train year: distribution (KS) [2011.0, 2012.0, 2016.0] -> [2011.0, 2011.0, 2016.0]; slices: model behaves like the reference
- **D3 truncated titles (gender=Women)**: shift: train text_words: distribution (KS) [3.0, 5.0, 7.0] -> [2.0, 4.0, 7.0]; train text_embedding: embeddings vs reference (AUC) 0.5 -> 0.746; train text_chars: values outside the reference range [13.0, 50.8] -> 0.26; train text_upper: values outside the reference range [0.143, 0.5] -> 0.0514; slices: val errors in [label=Flats] 35% -> 65%; F1 dropped for Flats
- **D4 season re-coded 60%**: shift: train season: new values 0 -> 0.6; slices: val errors in [label=Tops] 10% -> 16%
- **D5 label noise in season=Winter**: shift: matches the reference; slices: train label suspects in [season=Winter] 2% -> 30%; train label suspects in [year bin 4/4] 0% -> 20%; train label suspects in [label=Clutches] 0% -> 33%; F1 dropped for Flats; calibration error 0.006 -> 0.090
- **F1 label noise 20%**: shift: matches the reference; slices: val errors in [label=Perfume and Body Mist] 0% -> 14%; val errors in [label=Tops] 10% -> 20%; train label suspects in [label=Belts] 0% -> 44%; F1 dropped for Deodorant, Flats, Sandals, Perfume and Body Mist; calibration error 0.006 -> 0.216
- **F2 corrupt images 25%**: shift: train image_sharpness: values outside the reference range [5.428, 8.818] -> 0.204; train image_embedding: embeddings vs reference (AUC) 0.5 -> 0.616; train image_blockiness: values outside the reference range [0.412, 1.989] -> 0.127; train image_saturation: distribution (KS) [0.005250788759440184, 0.06850104033946991, 0.22689539194107056] -> [0.0, 0.063, 0.228]; slices: model behaves like the reference
- **F3 missing text 40%**: shift: train text_nonascii: null rate 0 -> 0.4; train text_digits: null rate 0 -> 0.4; train text_upper: null rate 0 -> 0.4; train text_oov: null rate 0 -> 0.4; slices: val errors in [label=Heels] 11% -> 22%; val errors in [label=Tops] 10% -> 17%; train label suspects in [label=Heels] 10% -> 15%
- **F4 3 classes at 5%**: shift: train label: value shares (PSI) None -> {}; slices: val errors in [label=Heels] 11% -> 42%; val errors in [embedding cluster 2] 14% -> 24%; val errors in [baseColour=Gold] 3% -> 15%; F1 dropped for Heels, Flats
- **F5 val->train leak 10%**: shift: matches the reference; slices: model behaves like the reference
- **F6 drop 90% of women**: shift: train gender: value shares (PSI) None -> {'Men': 0.818, 'Unisex': 0.069}; train label: value shares (PSI) None -> {}; train text_embedding: embeddings vs reference (AUC) 0.5 -> 0.672; train image_embedding: embeddings vs reference (AUC) 0.5 -> 0.659; slices: val errors in [label=Flats] 35% -> 56%; train label suspects in [label=Dresses] 2% -> 13%; F1 dropped for Flats, Clutches
- **F6 colour cast 30%**: shift: train image_saturation: values outside the reference range [0.0, 0.299] -> 0.306; train image_b: values outside the reference range [148.244, 250.596] -> 0.243; train image_embedding: embeddings vs reference (AUC) 0.5 -> 0.644; train image_brightness: distribution (KS) [176.3150634765625, 215.04132080078125, 244.93528747558594] -> [168.695, 208.009, 243.197]; slices: model behaves like the reference
- **F7 year as text**: shift: train year: null rate 0 -> 0.0516; val year: null rate 0 -> 0.0446; slices: model behaves like the reference
- **F8 leaked usage codes**: shift: train usage: new values 0 -> 0.9; slices: val errors in [label=Sandals] 5% -> 18%; val errors in [label=Clutches] 19% -> 42%; F1 dropped for Clutches, Flats, Sandals, Flip Flops
- **F8 watermark 6 classes**: shift: train image_corner: values outside the reference range [0.0, 42.386] -> 0.152; slices: val errors in [label=Sandals] 5% -> 16%; val errors in [label=Clutches] 19% -> 42%; F1 dropped for Clutches, Sandals
