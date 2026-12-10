# Screenshot sort — model result evidence for the slides

Built 2026-10-22 (Thu). Task: find, per model, the screenshot showing its **final F1 scores**.

- Screenshots searched: `~/Pictures`, `~/Desktop`, `~/Downloads`, `~/Documents/hack4dev`,
  modified Mon 19 – Thu 22 Oct 2026.
- **119 JupyterLab screenshots** found, all in `~/Pictures/Screenshots/`.
- Nothing was moved, renamed or deleted. Every file below is a **copy**. Parquet files were never opened.

## Bottom line (plain words)

You are covered for **all six models**. Every number I could read off a screenshot matches the
saved CSVs — I found **no mismatches** and no model without usable evidence.

The one thing to know: **Extra Trees has no screenshot of its own single run** (its `cmp_et`
result scrolled past without a solo capture). But Extra Trees' final numbers *are* fully visible
in the two all-model comparison screenshots, so it is not missing — just shown alongside the others.

The "LightGBM" result comes in **two versions**, both real and both captured:
1. **Standard LightGBM** (the one in the 6-model comparison): Madrid F1 **0.698**, Amsterdam avg **0.638**.
2. **LightGBM improved** (adds spatial smoothing to the Amsterdam predictions): Amsterdam avg **0.670**,
   peaking at **0.719** at n=200. This is your strongest transfer result.

## The best screenshot per model (what to put on the slides)

| Model | BEST file | What it shows | Madrid F1 | Amsterdam avg F1 | Matches CSV? |
|---|---|---|---|---|---|
| LightGBM (chosen) | `lightgbm/BEST_lightgbm.png` | `=== FINAL TABLE` from final.py | 0.698 | 0.638 | ✅ yes |
| LightGBM improved | `lightgbm_improved_final/BEST_lightgbm_improved.png` | `=== FINAL TABLE`, smoothed | 0.698 | 0.670 (0.719 @ n=200) | ✅ yes |
| XGBoost | `xgboost/BEST_xgboost.png` | `=== RESULT cmp_xgb` | 0.690 | 0.640 | ✅ yes |
| sklearn boosting (hgb) | `sklearn_boosting/BEST_sklearn_boosting.png` | `=== RESULT cmp_hgb` | 0.690 | 0.633 | ✅ yes |
| Random Forest | `random_forest/BEST_random_forest.png` | `=== RESULT cmp_rf` | 0.674 | 0.630 | ✅ yes |
| Extra Trees | `extra_trees/BEST_extra_trees.png` | accuracy_report, all models (ET row) | 0.661 | 0.630 | ✅ yes |
| Logistic regression | `logistic_regression/BEST_logistic_regression.png` | `=== RESULT cmp_lr` | 0.594 | 0.627 | ✅ yes |

**For a single "all models at once" slide**, use `comparison_all_models/comparison_table_all_models.png`
(the six-row table) or `comparison_all_models/comparison_barchart.png` (the bar chart). Both match the CSVs exactly.

## Full detail — every copied screenshot

Source folder for all originals: `~/Pictures/Screenshots/`

### lightgbm/  (chosen model, standard blend)
| Original (Screenshot From …) | Copy | Kind | Numbers seen | Matches CSV? | BEST |
|---|---|---|---|---|---|
| 2026-10-22 03-44-15.png | BEST_lightgbm.png / lightgbm_final_table.png | final_table | Madrid 0.698 / spatial 0.619 / Ams n5 0.535,n25 0.638,n50 0.661,n100 0.672,n200 0.686, avg 0.638 | ✅ | ★ |
| 2026-10-22 02-17-49.png | lightgbm_experiment_result_v2lgbm_nbr.png | experiment_result | same numbers (v2_lgbm_nbr run) | ✅ | |
| 2026-10-22 09-40-29.png | lightgbm_accuracy_report.png | accuracy_report | Madrid acc 0.701 / F1 0.698; Ams acc avg 0.645 / F1 avg 0.638 | ✅ | |
| 2026-10-22 03-44-00.png | lightgbm_transfer_curve.png | experiment_result (plot) | Amsterdam F1 vs n curve, Madrid CV line 0.698 | ✅ | |
| 2026-10-22 03-43-48.png | lightgbm_final_run_folds.png | experiment_result | final.py fold log, Madrid random 0.698, blend to 0.686 | ✅ | |

### lightgbm_improved_final/  (adds spatial smoothing)
| Original | Copy | Kind | Numbers seen | Matches CSV? | BEST |
|---|---|---|---|---|---|
| 2026-10-22 13-10-10.png | BEST_lightgbm_improved.png / lightgbm_improved_final_table.png | final_table | Madrid 0.698 / Ams n5 0.562,n25 0.669,n50 0.693,n100 0.707,n200 0.719, avg 0.670 | ✅ | ★ |
| 2026-10-22 13-00-10.png | lightgbm_improved_result.png | experiment_result | tr_sm run, blend_st_sm n5 0.562…n200 0.714 (methods per n) | ✅ | |
| 2026-10-22 13-09-52.png | lightgbm_improved_final_run.png | experiment_result | final.py --run-dir lightgbm_improved, fold log | ✅ | |
| 2026-10-22 13-09-59.png | lightgbm_improved_curve.png | experiment_result (plot) | Amsterdam F1 vs n curve, rises to ~0.72 | ✅ | |

### xgboost/
| Original | Copy | Kind | Numbers seen | Matches CSV? | BEST |
|---|---|---|---|---|---|
| 2026-10-22 05-13-47.png | BEST_xgboost.png / xgboost_experiment_result.png | experiment_result | Madrid 0.690 / Ams n5 0.539,n25 0.638,n50 0.662,n100 0.674,n200 0.686, avg 0.640 | ✅ | ★ |
| 2026-10-22 05-13-34.png | xgboost_experiment_run_partial.png | experiment_result (partial) | cmp_xgb run, fold log + partial blend | ✅ | |

### random_forest/
| Original | Copy | Kind | Numbers seen | Matches CSV? | BEST |
|---|---|---|---|---|---|
| 2026-10-22 05-26-21.png | BEST_random_forest.png / random_forest_experiment_result.png | experiment_result | Madrid 0.674 / Ams n5 0.524,n25 0.628,n50 0.652,n100 0.667,n200 0.680, avg 0.630 | ✅ | ★ |
| 2026-10-22 05-25-58.png | random_forest_experiment_run.png | experiment_result | cmp_rf run + partial result | ✅ | |

### sklearn_boosting/  (hgb)
| Original | Copy | Kind | Numbers seen | Matches CSV? | BEST |
|---|---|---|---|---|---|
| 2026-10-22 05-47-17.png | BEST_sklearn_boosting.png / sklearn_boosting_experiment_result.png | experiment_result | Madrid 0.690 / Ams n5 0.530,n25 0.630,n50 0.656,n100 0.667,n200 0.681, avg 0.633 | ✅ | ★ |

### logistic_regression/
| Original | Copy | Kind | Numbers seen | Matches CSV? | BEST |
|---|---|---|---|---|---|
| 2026-10-22 05-46-57.png | BEST_logistic_regression.png / logistic_regression_experiment_result.png | experiment_result | Madrid 0.594 / Ams n5 0.527,n25 0.625,n50 0.648,n100 0.663,n200 0.673, avg 0.627 | ✅ | ★ |

### extra_trees/  (no solo run screenshot — shown in the comparison tables)
| Original | Copy | Kind | Numbers seen | Matches CSV? | BEST |
|---|---|---|---|---|---|
| 2026-10-22 15-39-35.png | BEST_extra_trees.png | accuracy_report / comparison_table | ET row: Madrid F1 0.661, Ams avg 0.630 | ✅ | ★ |
| 2026-10-22 06-08-25.png | extra_trees_in_comparison_table.png | comparison_table | ET row: 0.661 / 0.591 / 0.453 / 0.525 / 0.628 / 0.652 / 0.667 / 0.680 / 0.630 | ✅ | |

### comparison_all_models/
| Original | Copy | Kind | Numbers seen | Matches CSV? |
|---|---|---|---|---|
| 2026-10-22 06-08-25.png | comparison_table_all_models.png | comparison_table | six-model table (XGB 0.690/0.640, LGBM 0.698/0.638, hgb 0.690/0.633, RF 0.674/0.630, ET 0.661/0.630, LR 0.594/0.627) | ✅ |
| 2026-10-22 06-06-37.png | comparison_barchart.png | comparison_table | `bac.compare_models()` bar chart, all six | ✅ |
| 2026-10-22 06-08-14.png | comparison_barchart_with_table.png | comparison_table | bar chart + table header | ✅ |
| 2026-10-22 15-39-35.png | accuracy_report_all_models.png | accuracy_report | accuracy + macro-F1 tables, all six models | ✅ |
| 2026-10-22 15-39-20.png | accuracy_report_hgb_et_lr.png | accuracy_report | per-fold accuracy/F1 for hgb, et, lr | ✅ |
| (file) runs/comparison/model_comparison.png | model_comparison_plot.png | comparison_table (plot) | saved bar-chart image (not a screenshot) | ✅ |

### not_used/  (26 files — smoke tests, errors, in-progress runs; NOT evidence)
Kept so you can confirm nothing real was skipped.
- **smoke** (15): any run with `--smoke` / "SMOKE TEST" / 3,000-pixel runs. Includes the early
  `=== FINAL TABLE` at `2026-10-22 03-08-15` — that one *looks* final but is a smoke run
  (only n=5/25/50, "Done in 137s"), so it is **not** usable. The real final table is
  `03-44-15` (in `lightgbm/`).
- **error** (8): NameError, pip-install failures, `--smoke`/`cmp_xgb` argument errors,
  `bac.run_dir` AttributeError, `tr_sm` TypeError.
- **progress** (3): final-run fold logs still counting, accuracy_report mid-run — no final table yet.

## Screenshots NOT copied (99 → the 20 above are the "useful" model shots; rest are not model results)

Of the 119, the following were **not** copied because they contain no model F1 scores. Listed so you
can verify nothing was missed:

- **Oct 19 (8 shots) + Oct 20 03:58 (2 shots) — 10 total, unrelated to the hackathon**: these are
  CoreRipper website, Postman API tests, `nexus` git/terminal, VLC errors, and a GitHub page.
- **Oct 21 06:00–11:30 (~24 shots) — JupyterLab setup + Notebook 2 EDA**: launcher, file browser,
  kernel menus, data-loading, class-distribution bars, reflectance time-series plots, band
  statistics/correlation. All exploration, no model results.
- **Scattered on both days (~15 shots)**: `htop`/`ps` system monitors, terminal `git`/`mv`/`tar`/`ls`
  file-wrangling, the Files app, Claude app chats, and a LightGBM/XGBoost/RF "characteristics"
  reference table (not F1). No F1 results.

(The copied smoke/error/progress shots are the model-related ones among the rest; everything here
is non-model or pure setup/EDA.)

## If you ever need to re-print the numbers on the server (no retraining)
- `%run accuracy_report.py --show` — prints the saved accuracy + macro-F1 table for all models.
- `import bac; bac.compare_models()` — prints the comparison bar chart + table.
Both read the saved CSVs, so they cost nothing and match what's above.

## Reference CSVs checked (read-only)
- `runs/comparison/accuracy_table.csv`, `runs/comparison/model_comparison.csv`
- `runs/lightgbm_improved/results/final_table.csv`
- `runs/{xgboost,random_forest,extra_trees,logistic_regression,lightgbm}/results/experiments.csv`
All screenshot numbers above agree with these files.
