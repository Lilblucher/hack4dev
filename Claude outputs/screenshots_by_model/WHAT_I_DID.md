# What I did — screenshot sort for the Hack4Dev slides

**Date:** Thursday 22 Oct 2026
**Task file:** `~/Downloads/CLAUDE_CODE_TASK_sort_screenshots.md`
**Goal:** For each of the six models, find the screenshot showing its **final F1 scores**, so they can go on the presentation slides as evidence.

This was a **find-look-and-copy** job only. I changed no code, no notebooks, no CSVs, and I never opened the parquet files.

---

## Steps I actually ran

### 1. Found the candidate screenshots
Searched `~/Pictures`, `~/Desktop`, `~/Downloads`, `~/Documents/hack4dev` for `.png/.jpg/.jpeg/.webp` modified Mon 19 – Thu 22 Oct 2026, skipping `.git`, `cache`, and the `f1_vs_log2n.png` plots.

- **119 JupyterLab screenshots** found, all in `~/Pictures/Screenshots/`
  - Mon 19 Oct: 8 · Tue 20 Oct: 2 · Wed 21 Oct: 61 · Thu 22 Oct: 48
- Excluded as not-screenshots: 5 CoreRipper images in `~/Pictures/news/`, and 15 generated plot files (`f1_vs_log2n.png`, `model_comparison.png`, `analysis/*.png`).

### 2. Loaded the reference numbers from the CSVs (read-only)
Read `accuracy_table.csv`, `model_comparison.csv`, `lightgbm_improved/.../final_table.csv`, and the per-model `experiments.csv` files so I had the true numbers to check each screenshot against.

### 3. Opened and classified all 119 screenshots
Looked at every image, read the on-screen text, tagged each with model + kind (final_table / experiment_result / comparison_table / accuracy_report / smoke / error / progress / other), noted the visible F1 numbers, and marked whether they matched the CSVs.

### 4. Copied (never moved) the useful ones into a sorted tree
Created `~/Documents/hack4dev/Claude outputs/screenshots_by_model/` with one folder per model, plus `comparison_all_models/` and `not_used/`. Renamed each copy so it's self-explanatory.

### 5. Picked the best screenshot per model
Chose the complete, readable, CSV-matching one as `BEST_<model>.png` in each folder.

### 6. Wrote `INDEX.md`
Full table: original → copy → model → kind → numbers seen → matches CSV? → BEST, plus the missing-model note and the "re-print without retraining" commands.

---

## What I found

**All six models are covered, and every number I read matches the saved CSVs — no mismatches.**

| Model | Madrid F1 | Amsterdam avg F1 | BEST file |
|---|---|---|---|
| LightGBM (chosen) | 0.698 | 0.638 | `lightgbm/BEST_lightgbm.png` |
| LightGBM improved | 0.698 | 0.670 (0.719 @ n=200) | `lightgbm_improved_final/BEST_lightgbm_improved.png` |
| XGBoost | 0.690 | 0.640 | `xgboost/BEST_xgboost.png` |
| sklearn boosting | 0.690 | 0.633 | `sklearn_boosting/BEST_sklearn_boosting.png` |
| Random Forest | 0.674 | 0.630 | `random_forest/BEST_random_forest.png` |
| Extra Trees | 0.661 | 0.630 | `extra_trees/BEST_extra_trees.png` |
| Logistic regression | 0.594 | 0.627 | `logistic_regression/BEST_logistic_regression.png` |

### Two things to know
1. **Extra Trees has no screenshot of its own run** — the `cmp_et` result scrolled past without a solo capture. Its final numbers are still fully visible in the two all-model comparison screenshots, so it's not missing; that comparison shot is its BEST.
2. **A trap in `not_used/`:** the `=== FINAL TABLE` at `03-08-15` *looks* final but is a **smoke test** (n=5/25/50 only, "Done in 137s"). The real LightGBM final table is `03-44-15`, which is in `lightgbm/`.

---

## What was copied

55 files total (54 screenshots + the model_comparison plot), plus `INDEX.md`:

| Folder | Files | Contents |
|---|---|---|
| `lightgbm/` | 6 | BEST final table + v2_lgbm_nbr result + accuracy_report + transfer curve + fold log |
| `lightgbm_improved_final/` | 5 | BEST improved final table + result + final run + curve |
| `xgboost/` | 3 | BEST result + run |
| `random_forest/` | 3 | BEST result + run |
| `sklearn_boosting/` | 2 | BEST result |
| `logistic_regression/` | 2 | BEST result |
| `extra_trees/` | 2 | BEST (from comparison) + comparison-table crop |
| `comparison_all_models/` | 6 | 6-model table, bar chart, accuracy_report, model_comparison plot |
| `not_used/` | 26 | 15 smoke + 8 error + 3 in-progress shots (so nothing real looks skipped) |

The other ~73 screenshots were setup, data-exploration (EDA), or unrelated apps (CoreRipper, Postman, terminals) — listed in `INDEX.md`, not copied.

---

## What I did NOT touch
- No `.py`, notebook, or `.csv` was edited.
- No parquet file was opened or trained on.
- No original screenshot was moved, renamed, or deleted.
- Nothing was uploaded anywhere.

## Next step for you
Give the `BEST_*` images to the main chat to drop into the slides. If you ever need the numbers reprinted on the server without retraining: `%run accuracy_report.py --show` or `import bac; bac.compare_models()`.
