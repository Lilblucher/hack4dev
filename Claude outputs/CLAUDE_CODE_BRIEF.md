# Brief for Claude Code: Hack4Dev "Building Age Classification" (data analysis only)

> **How to use this file:** save it as `CLAUDE.md` in `~/Documents/hack4dev/`. Claude Code reads `CLAUDE.md` automatically when it starts in that folder.
>
> This brief was written by the "main chat" (Claude in the Claude app), which wrote the pipeline code. Clive relays messages between chats by carrying `.md` files.

---

## 0. Ground rules (read first, follow always)

1. **DATA ANALYSIS ONLY. Do NOT train models or run the experiment scripts on this laptop.**
   - Never run `run_experiment.py`, `final.py`, `transfer.py`, `predict.py`, `bac.madrid_cv`, `bac.transfer_eval` or `bac.fit_model`.
   - Never run any LightGBM / XGBoost / Random Forest training.
   - All training happens on the hackathon's JupyterLab server (16 CPUs, 128 GB). This laptop is far smaller.
   - Allowed: reading files, pandas/numpy statistics, groupbys, histograms, correlations, small plots.
2. **Never modify, move or delete the original data:** `madrid_train.parquet`, `amsterdam_data.parquet`, any `.tar.gz`, the notebooks.
   - Extract archives into a **new folder** (e.g. `~/Documents/hack4dev/analysis/extracted/`). Never extract over existing files.
   - Write all new output into `~/Documents/hack4dev/analysis/`.
3. **Mind memory.**
   - `madrid_train.parquet` has 3.17 M rows × 48 columns. Load **only the columns you need**: `pd.read_parquet(path, columns=[...])`. Downcast to `float32`. Delete DataFrames when done.
   - Never load both cities with all columns at once.
4. **Git:** this folder is a git repo (GitHub `Lilblucher`). **Never `git add` or commit** `*.parquet`, `*.tar.gz`, `*.joblib`, `cache/` or `analysis/extracted/`. Don't commit or push at all unless Clive asks.
5. **Explain like a teacher.**
   - Clive is a strong web developer (Django, Node, Postgres) but **new to ML, statistics and data science**.
   - Before every command, say in one plain sentence what it does.
   - After every result, say what it means in plain words.
   - Avoid jargon, or define it the first time.
6. **Clive works alone.** In anything written for the presentation, say "I/my", never "we/our".
7. **Ask before** installing packages, creating files outside `analysis/`, or anything that takes more than a few minutes.

---

## 1. The hackathon in one page

**Task:** classify each 30 m × 30 m Landsat pixel (a pixel that contains buildings) into a **building-age class 1–4**, using its yearly satellite brightness over 1984–2025.

| Class | Madrid | Amsterdam |
|---|---|---|
| 1 (oldest) | before 1960 | before 1945 |
| 2 | 1960–1984 | 1945–1984 |
| 3 | 1984–2004 | 1984–2004 |
| 4 (newest) | 2004–2024 | 2004–2024 |

Labels are **not** in the files. They come from `weighted_mean_year` (the area-weighted mean construction year of the buildings in the pixel):

```python
pd.cut(weighted_mean_year, bins=[-inf, E, 1984, 2004, inf], labels=[1, 2, 3, 4])
```

E = 1960 for Madrid and 1945 for Amsterdam. The bins are right-inclusive: exactly 1960 is Class 1.

**Set-up:**
1. Train on **Madrid**.
2. Transfer to **Amsterdam** using only **n = 5, 25, 50, 100, 200 labelled pixels per class**.
3. Report **macro F1**: the average F1 over the 4 classes, so every class counts equally, from 0 to 1. For Madrid, use cross-validation (mean ± std). For Amsterdam, average over 20 random draws of the n labelled pixels (seed 42).

The organisers also score both cities on **hidden held-out test sets**.

**Deliverables:**
1. The Madrid model.
2. Transfer code (n as a parameter, fixed seed).
3. A PowerPoint: ≤150-word abstract on slide 1, the F1 table with error bars, and an F1 vs log2(n) plot.
4. A ≤300-word written justification.

**Prizes:**
- best **average** Amsterdam F1 (over the five n)
- best **peak** Amsterdam F1
- best **low-data** F1 (**n = 25** only; the hardest)
- best **originality**

**Deadline:** modelling freezes **Thursday 22 Oct 2026, about 14:00** (Africa/Lusaka, UTC+2). Clive presents **Friday morning**.

---

## 2. The data files (in `~/Documents/hack4dev/`)

| File | What it is |
|---|---|
| `madrid_train.parquet` (142 MB) | Madrid: 3,172,765 rows (pixel × year) × 48 columns; 76,263 unique pixels |
| `amsterdam_data.parquet` (44 MB) | Amsterdam: 1,062,877 rows; 25,992 unique pixels |
| `hack4dev_final.tar.gz` (29 MB) | **Latest server results.** Contains `runs/` (all results and models), all `*.py` scripts and `experiments.ipynb`. No data, no cache. |
| `hack4dev_results.tar.gz`, `results.tar.gz` | **Older, superseded** archives (first LightGBM run only) |
| `Claude outputs/` | Pipeline scripts and documents from the main chat (see §4) |
| `1_Introduction…ipynb` … `4-Modelling…ipynb` | The organisers' four notebooks (local copies) |
| `Hack4Dev: Computing Resources for the Hackathons.txt` | Transcript of the organisers' video about the server |
| `HANDOFF*.md` | Earlier handoff notes (partly outdated; **this file wins** where they disagree) |

**Parquet columns:** `pixel_id`, `city`, `year`, `px_key`, `py_key` (grid indices, 30 m steps), `pixel_x`, `pixel_y`, `coverage` (fraction of the pixel covered by buildings, ≥ 0.15), `weighted_mean_year`. Then, for each observation slot N = 1, 2, 3 (up to 3 summer scenes per year): `Blue_N`, `Green_N`, `Red_N`, `NIR_N`, `SWIR1_N`, `SWIR2_N`, `QA_PIXEL_N`, `QA_RADSAT_N`, `doy_N`, `scene_id_N`, `dataset_N`, `qa_valid_N`.

**Cleaning rule used everywhere** (the "flat view"):
1. For each row, take the **first slot whose `qa_valid_N` is True**.
2. Drop rows with any band missing.
3. Drop rows with **Blue > 15,000** (a hazy Landsat 7 scene from 2003 slips past the QA flag).

**Numbers to verify** (measured on the server):
- Blue>15k rows removed: Madrid 34,845; Amsterdam 12,917.
- Rows left: Madrid 3,137,920; Amsterdam 1,049,960.
- Pixels per class, Madrid: 13,794 / 27,152 / 18,672 / 16,645.
- Pixels per class, Amsterdam: 7,568 / 8,802 / 6,745 / 2,877.

`Claude outputs/check_data.py` checks all of this (read-only, about 1 minute): `python "Claude outputs/check_data.py"`.

**Known data facts:**
- Class 2 is the largest class in both cities.
- Class 4 is 22% of Madrid but only 11% of Amsterdam.
- Whole years shift brightness for all classes at once (scene/weather effects).
- Amsterdam is darker than Madrid in all bands.
- Red/NIR/SWIR still reach about 64–66k after the Blue cap.
- 23 Madrid and 7 Amsterdam rows contain a 0.
- Many pixels sit right next to a class boundary year (label noise).

---

## 3. The pipeline (already built; runs on the server)

All code is in `bac.py`. The scripts are thin wrappers around it.

1. **`load_city`:** applies the cleaning above, builds a cube `[pixel, year, band]`, and caches it.
2. **`build_features`:** two feature sets.
   - **`base`:** the organisers' 60 features.
   - **`v2`** (used, 112 features):
     - Subtract the **city-wide median of each band/index for each year** (removes scene effects).
     - Fill gaps.
     - For 6 bands + 5 indices (NDVI, NDBI, UI, MNDWI, BSI) compute: median, IQR, early/mid/late medians, late−early, slope, median abs yearly change, the biggest smoothed jump, and its year.
     - Plus `--nbr 5`: means over the 5×5 pixel neighbourhood (+23) → **135 features**.
3. **Scaling `percity`:** each city standardised on its own pixels.
4. **Model:** LightGBM, class-balanced (also XGBoost, RF, ExtraTrees, sklearn HGB and logistic regression in the comparison).
5. **Madrid CV:** random 5-fold (×5 repeats in the final run) **plus spatial-block CV** (64×64-pixel blocks, about 1.9 km). The spatial version is the honest one; neighbouring pixels leak.
6. **Amsterdam transfer**, methods:
   - **`proto`:** the organisers' nearest class-mean.
   - **`recal`:** logistic regression on the Madrid model's 4 log-probabilities.
   - **`stack`:** logistic regression on features + Madrid log-probabilities.
   - **`blend`** = the average of the three (**current winner**).
   - **New, being tested now:**
     - **`blend_em`:** EM class-prior correction.
     - **`blend_tp`:** prototypes refined with unlabelled pixels.
     - **`blend_st`** / **`st_only`:** self-training on confident pseudo-labels.
   - **New Madrid weightings, being tested now:**
     - **`boundary`:** pixels within 3 years of a class boundary count less.
     - **`coverage`:** high-coverage pixels count more.

**Server folder layout** (mirrored in the tar):

```
runs/
  development/results/experiments.csv     early tests: baseline, percity, v2_lgbm, cov, nbr …
  lightgbm/results/  final_table.csv, final_draws.csv, madrid_confusion.csv, final_config.json, f1_vs_log2n.png, experiments.csv
  lightgbm/models/   stage1.joblib (Madrid model), amsterdam_n25_seed42.joblib
  xgboost/ random_forest/ extra_trees/ sklearn_boosting/ logistic_regression/   results/experiments.csv
  comparison/        model_comparison.csv, model_comparison.png
  */smoke/           quick test runs on small samples (ignore for results)
```

**`experiments.csv` columns:** `experiment, time, notes, madrid_random(_std), madrid_spatial(_std), zero_shot, method, n, f1_mean, f1_std, draws`. There is one row per (experiment, transfer method, n). Rows ending in `_SMOKE` are quick tests: exclude them.

**`final_draws.csv`:** `method, n, draw, f1`. The F1 of every single random draw in the final run. Draw d at a given n uses the same labelled pixels for every method, so **method comparisons are paired**.

**Don't load the `.joblib` model files** unless asked. They are about 20 MB each, and loading them needs the same library versions as the server.

---

## 4. Results so far

**Final LightGBM run** (seed 42; v2 + 5×5 neighbours + blend):

| Score | Value |
|---|---|
| Madrid random CV | 0.6979 ± 0.0029 |
| Madrid spatial CV | 0.6188 ± 0.0265 |
| Amsterdam n=5 | 0.5350 ± 0.047 |
| Amsterdam n=25 | 0.6376 ± 0.012 |
| Amsterdam n=50 | 0.6609 ± 0.008 |
| Amsterdam n=100 | 0.6723 ± 0.007 |
| Amsterdam n=200 | 0.6857 ± 0.005 |
| **Amsterdam average** | **0.6383** |
| Zero-shot | 0.4958 |

**Organisers' baseline** (RF + proto): Madrid 0.628 (spatial 0.579); Amsterdam 0.535 / 0.600 / 0.613 / 0.614 / 0.613; average 0.595.

**Model comparison** (same inputs, blend):

| model | Madrid | spatial | n=5 | n=25 | n=50 | n=100 | n=200 | avg |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.690 | 0.618 | 0.539 | 0.638 | 0.662 | 0.674 | 0.686 | 0.640 |
| LightGBM | 0.698 | 0.619 | 0.535 | 0.638 | 0.661 | 0.672 | 0.686 | 0.638 |
| sklearn HGB | 0.690 | 0.614 | 0.530 | 0.630 | 0.656 | 0.668 | 0.682 | 0.633 |
| Extra Trees | 0.661 | 0.591 | 0.525 | 0.628 | 0.652 | 0.667 | 0.680 | 0.631 |
| Random Forest | 0.674 | 0.600 | 0.524 | 0.628 | 0.652 | 0.667 | 0.680 | 0.630 |
| Logistic reg. | 0.594 | 0.577 | 0.527 | 0.625 | 0.648 | 0.663 | 0.673 | 0.627 |

**Interpretation so far:**
- The model choice barely matters for Amsterdam (spread 0.013), so LightGBM is kept.
- n=5 is not improved.
- The main error is Class 1 → Class 2 (about 30% of Class 1).
- The neighbour features help Madrid random CV much more than spatial CV, so part of that gain is leakage.

---

## 5. What Clive wants from you: an analytical scan to find what could still improve the score

Work in `~/Documents/hack4dev/analysis/`. Do these in order, and explain each one in plain words.

**A. Read the results archive** (no training):
1. Extract `hack4dev_final.tar.gz` into `analysis/extracted/`.
2. Build one table from all `runs/*/results/experiments.csv`, excluding `_SMOKE` rows: every experiment × method × n.
3. From `runs/lightgbm/results/final_draws.csv`, for each n: compare `blend` against the other methods **draw by draw**. Report:
   - the mean difference
   - how many of the 20 draws blend wins
   - which method is best per n
4. Report the Madrid confusion matrix (`madrid_confusion.csv`) and explain it in plain words.
5. If new rows from `tr_new`, `w_boundary` or `w_coverage` exist (they're being run on the server now), compare them with `blend` / `v2_lgbm_nbr` the same way.

**B. Light analysis of the raw data** (pandas only, selected columns):
1. **Boundary label noise:** per city, how many pixels have `weighted_mean_year` within ±1, ±3 and ±5 years of each class boundary (E, 1984, 2004)? This sizes the `boundary` weighting idea.
2. **Coverage vs class:** the distribution of `coverage` per class and city. Do low-coverage pixels have noisier labels? For example, are they more mixed-age? A rough proxy is fine.
3. **Class mix and spatial layout:** a scatter or heatmap of `px_key`/`py_key` coloured by class, per city.
   - How clustered are the classes?
   - What does this mean for neighbour features and for a possibly spatially separate hidden test set?
4. **City shift:** compare per-band yearly medians, Madrid vs Amsterdam, before and after subtracting each city's yearly median. This shows whether the "year normalisation" really removes the city offset.
5. **Remaining outliers:** how many flat-view rows still have any band ≥ 30,000, or a 0? Which years and scenes (`scene_id`)?
6. **Observation density:** valid observations per pixel per period (1984–2003 vs 2004+), per class and city. Are some classes systematically under-observed?

**C. Write the findings** to `analysis/FINDINGS.md`:
- One section per analysis: what was done, the key numbers, a plain-language meaning, and an **implication for the model** (keep / try / ignore).
- End with a **short ranked list of concrete changes**, ranked by expected gain vs time.
- Remember that modelling freezes at about 14:00 Thursday, and that a full final run on the server takes about 50 minutes.
- Note which changes need only the Amsterdam step (fast, about 5 minutes) and which need retraining the Madrid model.

Save plots as PNG in `analysis/`. Clive will carry `FINDINGS.md` back to the main chat, which turns it into code changes and slides.

---

## 6. Things not to do

- No model training or cross-validation, and no running of `run_experiment.py` / `final.py` / `transfer.py` / `predict.py` (see rule 1).
- Don't change the class boundaries or the cleaning rule.
- Don't edit the scripts in `Claude outputs/`. The main chat owns them, and the server copies must stay identical.
- Don't present untested ideas as results. Label them as "ideas to test on the server".
- Open questions for the organisers: four vs five Amsterdam scores; whether the hidden test set is spatially separate; whether the boundary years are final; the server shutdown time. Don't guess the answers.
