# Task for Claude Code: find and sort my model-result screenshots (Hack4Dev)

Written by the main chat, Thu 22 Oct 2026. Clive carries this file.

**Read `CLAUDE.md` first.** Its rules still apply:
- Explain in plain language. I'm new to ML.
- I work alone: "I/my".
- No training on the parquet files.

This task is **only finding, looking at and copying image files**. No code changes to the pipeline.

## Goal

During the hackathon I took screenshots of each model's results in JupyterLab. They're mixed together with other screenshots. I need, for **each model**, the screenshot that shows its **final F1 scores**, so they can go into the presentation slides as evidence.

**The six models:**

| Model | Code | Results folder on the server |
|---|---|---|
| LightGBM (my chosen model) | `lgbm` | `runs/lightgbm`, `runs/lightgbm_improved` |
| XGBoost | `xgb` | `runs/xgboost` |
| Random Forest | `rf` | `runs/random_forest` |
| Extra Trees | `et` | `runs/extra_trees` |
| sklearn boosting | `hgb` | `runs/sklearn_boosting` |
| Logistic regression | `lr` | `runs/logistic_regression` |

## Steps

**1. Find the candidate images.**
- Search these folders (recursively) for `.png`, `.jpg`, `.jpeg` and `.webp` files modified between **Mon 19 Oct and Thu 22 Oct 2026**:
  - `~/Pictures` (including `~/Pictures/Screenshots`)
  - `~/Desktop`
  - `~/Downloads`
  - `~/Documents/hack4dev`
- Skip `.git`, `cache` and `hack4dev_final*/runs/**/f1_vs_log2n.png` (those are plots, not screenshots).
- First show me how many images you found and in which folders, before opening them.

**2. Look at each image** and classify it. Read the text in it:

| Field | Values |
|---|---|
| **model** | lgbm / xgb / rf / et / hgb / lr / several / none |
| **kind** | see the list below |

The **kind** of each image is one of:
- `final_table`: the `=== FINAL TABLE` output from `final.py`
- `experiment_result`: the output from `run_experiment.py --exp cmp_xxx` or `tr_sm`, showing the Madrid CV and Amsterdam n=5…200 F1
- `comparison_table`: `bac.compare_models()` output or `model_comparison.png`
- `accuracy_report`: `accuracy_report.py` output (accuracy + macro F1)
- `smoke`: any run with `--smoke` or "SMOKE TEST" in it. **Not usable as evidence.**
- `progress`: a run still in progress, no final numbers
- `error`, `other`

Also note:
- **the numbers visible**: Madrid F1, and Amsterdam F1 at each n / average
- **is it complete?** Is the final F1 fully visible, or cut off?

**3. Check the numbers against the saved results.** Use the CSV files on the laptop (read only):
- `~/Documents/hack4dev/hack4dev_final1/runs/comparison/accuracy_table.csv`
- `~/Documents/hack4dev/hack4dev_final1/runs/comparison/model_comparison.csv`
- `~/Documents/hack4dev/hack4dev_final1/runs/*/results/experiments.csv`
- `~/Documents/hack4dev/hack4dev_final1/runs/lightgbm_improved/results/final_table.csv`

Mark each screenshot **matches / doesn't match / can't tell**. Expected values, for a quick check (Madrid F1, then Amsterdam average F1; blend, before smoothing):

| Model | Madrid F1 | Amsterdam avg F1 |
|---|---|---|
| lgbm | 0.698 | 0.638 |
| xgb | 0.690 | 0.640 |
| hgb | 0.690 | 0.633 |
| rf | 0.674 | 0.630 |
| et | 0.661 | 0.630 |
| lr | 0.594 | 0.627 |

The LightGBM improved final: Amsterdam 0.562 / 0.669 / 0.693 / 0.707 / 0.719, average 0.670.

**4. Copy (don't move) the useful ones** into:
```
~/Documents/hack4dev/Claude outputs/screenshots_by_model/
    lightgbm/  xgboost/  random_forest/  extra_trees/  sklearn_boosting/  logistic_regression/
    lightgbm_improved_final/   comparison_all_models/   not_used/
```
- Rename each copy so it's clear, e.g. `xgboost_experiment_result_1.png` or `lightgbm_improved_final_table.png`.
- `not_used/` is for smoke tests, errors and progress shots, so I can check you didn't miss anything.
- **Never move, rename or delete my original files.**

**5. Pick the best screenshot per model.** That's the one that's complete, readable, matches the CSV and shows the final F1 scores. Copy it as `BEST_<model>.png` in that model's folder.

**6. Write `screenshots_by_model/INDEX.md`** with:
- a table: original path → copy path → model → kind → numbers seen → matches CSV? → BEST?
- **missing models**: any model with no usable screenshot. For those, say which command on the server would print the results again without retraining:
  - `%run accuracy_report.py --show` prints the saved accuracy and F1 table for all models.
  - `import bac; bac.compare_models()` prints the comparison.
- any screenshot whose numbers don't match the CSVs (possibly an older run)

**7. Show me the INDEX** in plain words. I'll then give the `BEST_*` images to the main chat, which adds them to the slides.

## Don't

- Don't edit any `.py` script, notebook or CSV.
- Don't open or train on the parquet files.
- Don't upload anything anywhere.
