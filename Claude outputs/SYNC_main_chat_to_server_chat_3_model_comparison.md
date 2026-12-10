# SYNC 3: main chat → server chat (model comparison + new folder layout)

Thu 22 Oct 2026. Clive carries this file between the chats.

**How to work with Clive:**
- Before every command, say in plain language what it does.
- Explain every result in plain language. He is new to ML and statistics.
- Ask for one screenshot at a time.
- He works **alone**: say "I/my", never "we/our".
- **Modelling stops Thursday about 14:00.** He presents Friday morning.

---

## 1. Where things stand

**Final LightGBM run: done and backed up.** `final.py` ran with seed 42 and v2 features + 5×5 neighbours + blend.

| Score | Value |
|---|---|
| Madrid random CV | 0.6979 ± 0.0029 |
| Madrid spatial CV | 0.6188 ± 0.0265 |
| Amsterdam n=5 | 0.5350 |
| Amsterdam n=25 | 0.6376 |
| Amsterdam n=50 | 0.6609 |
| Amsterdam n=100 | 0.6723 |
| Amsterdam n=200 | 0.6857 |
| Amsterdam average | 0.6383 |
| Zero-shot | 0.4958 |

- `transfer.py --n 25` gave 0.6519 (one draw).
- Archive `hack4dev_results.tar.gz` downloaded to the laptop and checked complete.

**The instructor asked for other models to be compared.** XGBoost and Random Forest were named. I also added Extra Trees, scikit-learn boosting and logistic regression.

**Clive asked for one folder per model,** so that during the presentation he can rerun any model cleanly.

## 2. New folder layout on the server (already done)

```
Building_Age_Classification/
├── data/          the two parquet files
├── cache/         cleaned copies (shared by all models)
├── bac.py, run_experiment.py, final.py, transfer.py, predict.py   ← one copy of the code
├── experiments.ipynb
└── runs/
    ├── development/results/experiments.csv   ← old results/results.csv (baseline, percity, v2_lgbm, cov, nbr …)
    ├── lightgbm/      results/ models/ smoke/  ← the finished final run (moved, not rerun)
    ├── xgboost/  random_forest/  extra_trees/  sklearn_boosting/  logistic_regression/   (created on first run)
    └── comparison/    model_comparison.csv + model_comparison.png
```

**What is already done:**
- Clive moved `results/`, `models/` and `smoke/` into `runs/lightgbm/`.
- He moved `results.csv` to `runs/development/results/experiments.csv`.
- `ls` confirmed the layout.

**One leftover, possibly still there:** empty stray folders `runs/lightgbm/runs/lightgbm` and `runs/lightgbm/runs`. Remove them with:

```
rmdir runs/lightgbm/runs/lightgbm runs/lightgbm/runs
```

`rmdir` only deletes empty folders.

**What else is done:**
- The 5 new scripts were uploaded.
- `%pip install xgboost` succeeded, installing xgboost 3.4.1 into `/shared/venv`.

**Last state:** `%run run_experiment.py --exp cmp_xgb` failed with `module 'bac' has no attribute 'run_dir'`. That's only because the kernel still held the old `bac.py`. **Fix: Kernel → Restart Kernel, then rerun.** Rule: restart the kernel after every upload of `bac.py`.

## 3. What the new code does

**Output goes to the model's folder automatically:**
- `run_experiment.py` writes to `runs/<model>/results/experiments.csv`.
- `--smoke` runs write to `runs/<model>/smoke/…`.
- Early tests (`baseline`, `percity`, …) write to `runs/development/`.

**New comparison experiments.** These have identical inputs to the winner (v2 features + 5×5 neighbours, per-city scaling, all 4 transfer methods, 20 draws, seed 42). Only the model changes:

| Experiment | Model | Folder |
|---|---|---|
| `v2_lgbm_nbr` (already run) | LightGBM | its row is in `runs/development/` |
| `cmp_xgb` | XGBoost (700 trees, depth 6) | `runs/xgboost/` |
| `cmp_rf` | Random Forest (500 trees, balanced) | `runs/random_forest/` |
| `cmp_et` | Extra Trees (500 trees, balanced) | `runs/extra_trees/` |
| `cmp_hgb` | scikit-learn HistGradientBoosting | `runs/sklearn_boosting/` |
| `cmp_lr` | Logistic regression | `runs/logistic_regression/` |

**`final.py`:**
- Its defaults are now the winning setup (v2, `--nbr 5`, blend), so only `--model` is needed.
- It writes to `runs/<model>/`. `--smoke` writes to `runs/<model>/smoke/`.

**`transfer.py`:** takes `--model` (default `lgbm`) and reads and writes `runs/<model>/models/`.

**`bac.compare_models()`:**
- Combines all `runs/*/results/experiments.csv` (smoke rows excluded).
- Prints one row per model, using the `blend` method.
- Saves `runs/comparison/model_comparison.csv` and `model_comparison.png`.

**Tested in the main chat** on fake data: every model runs end to end, and so do `final.py`, `transfer.py`, `predict.py` with XGBoost and the folder routing. The scores on fake data mean nothing.

## 4. Order of runs (one at a time; screenshot the `=== RESULT` block each time)

1. **Restart the kernel**, then:

   ```python
   %run run_experiment.py --exp cmp_xgb
   ```

   - The header must show `results -> runs/xgboost/results/experiments.csv`.
   - Fold lines appear every 20 s to 2 min.
2. Then:

   ```python
   %run run_experiment.py --exp cmp_rf
   ```

   XGBoost and Random Forest are the instructor's two models: highest priority.
3. If time allows, in this order (`cmp_lr` is the fastest):

   ```python
   %run run_experiment.py --exp cmp_lr
   %run run_experiment.py --exp cmp_et
   %run run_experiment.py --exp cmp_hgb
   ```
4. The side-by-side table and chart:

   ```python
   import bac; bac.compare_models()
   ```

   Screenshot the table and send it to the main chat.

**Time per run:** roughly 5–20 min, depending on server load (another participant used all 16 CPUs earlier). If a run shows no new line for more than 10 minutes, screenshot it. `%env BAC_JOBS=4` before `%run` lowers the thread count.

**Don't run two experiments at once.**

## 5. Decision after the comparison

- **LightGBM still best** (Amsterdam average, then n=25):
  - nothing to rerun
  - the main chat adds a "Which model is best?" slide with the comparison table/chart
  - the main chat updates the PDF guide
- **Another model clearly better:**
  - run `%run final.py --model <name> --smoke` first (2 min)
  - then `%run final.py --model <name>` (about 50 min)
  - then `%run transfer.py --n 25 --model <name>`
  - this must **start well before 14:00**
  - the main chat then updates the slide numbers

  "Clearly" means more than about 0.01 on the Amsterdam average, which is bigger than the draw-to-draw wobble.

## 6. Download at the end (Thursday evening)

In the Terminal, inside `Building_Age_Classification`:

```
tar -czf hack4dev_results.tar.gz runs *.py experiments.ipynb
```

This packs every model's results and models, the scripts and the notebook into one file. Then right-click it → Download.
- Don't include `data/` or `cache/`.
- This overwrites the earlier archive of the same name, which is fine because the old content is inside `runs/lightgbm/` now.

## 7. Presentation-day reruns (for reference)

| Command | What it does |
|---|---|
| `%run final.py --model lgbm --smoke` | 2-min rehearsal; output goes to `runs/lightgbm/smoke/` |
| `%run transfer.py --n 25 --model lgbm` | Deliverable 2 on the saved winner |
| `%run run_experiment.py --list` | Lists every experiment name |
