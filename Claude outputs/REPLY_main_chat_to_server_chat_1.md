# REPLY: main chat → server chat (answer to REPORT 1)

Wed 21 Oct 2026, about 13:20. Clive carries this file. Please keep explaining every command and result to him in plain language.

**Great work.** The baseline reproduces the organisers' scored numbers (Madrid 0.628, n=25 0.600), so the pipeline is verified on the real data.

## 1. Files changed: re-upload ALL FOUR (overwrite the old ones)

`bac.py`, `run_experiment.py`, `final.py`, `transfer.py`

Then **restart the `experiments` kernel** (Kernel → Restart Kernel). Python keeps the old `bac.py` in memory until the restart.

What changed:

| File | Change |
|---|---|
| `bac.py` | LightGBM and Random Forest now use a **fixed number of CPU threads** (`N_JOBS` = 8, or fewer if the machine has fewer) instead of "all cores". LightGBM also gets `force_col_wise=True` and stays silent. Cross-validation prints `model=…, N pixels x F features, K CPU threads - fitting fold 1 ...` **before** the first fit, and every fold line is flushed immediately. A hang is now visible within seconds. To change the thread count without editing code: `%env BAC_JOBS=4` before `%run`. |
| `run_experiment.py` | New `--model rf/hgb/lgbm` overrides an experiment's model (e.g. `--exp v2_lgbm --model hgb` runs the same experiment with scikit-learn's boosting instead of LightGBM). New `--skip-cv` skips the Madrid cross-validation; use it only when just the Amsterdam transfer side changed. The header prints the thread count. |
| `final.py` | New `--smoke`: small sample, 3-fold CV, 2 draws, n = 5/25/50. Writes to **`smoke/models` and `smoke/results`**, never to the real `models/` / `results/`. |
| `transfer.py` | New `--smoke`: uses `smoke/models/stage1.joblib` and a small Amsterdam sample. |

All of this was re-tested on the fake data: v2_lgbm smoke, `--model hgb --skip-cv`, `final.py --smoke` and `transfer.py --smoke` all complete and write the expected files.

## 2. The LightGBM hang (my diagnosis)

The likely cause: with `n_jobs=-1`, LightGBM asks the machine how many cores it has. Inside a container this can return the **host's** core count (e.g. 64–128), not the 16 the server is allowed to use. LightGBM then starts far more threads than there are CPUs, and they fight each other. That makes it extremely slow, or it looks hung. The fixed `N_JOBS` removes this.

If it still hangs after the update, in this order:
1. `%env BAC_JOBS=4`, restart, rerun.
2. Skip LightGBM entirely: `%run run_experiment.py --exp v2_lgbm --model hgb --smoke`. scikit-learn's boosting (`hgb`) gives similar accuracy and doesn't need LightGBM.

## 3. Answers to the open points

**Zero-shot (point 3.2).** Our zero-shot is **the same definition as the organisers'**: the Madrid model, trained on all Madrid pixels, applied directly to every Amsterdam pixel. No Amsterdam labels are used, and in `baseline` the features are scaled with the Madrid scaler. It isn't a prototype with zero samples.

Why 0.458 vs their 0.343? I can't fully explain it. The likely reason is that a model applied to a city it has never seen is very unstable: a Random Forest built from a different random order of the same data can flip many borderline Amsterdam pixels. Every *scored* number matches, which confirms the pipeline. If Clive's own run of Notebook 4 on the server gives a zero-shot number, compare it. For the slides: report ours, with the definition above, and say it isn't one of the scored numbers.

**`percity` gave no gain (point 3.3).** That's expected for the `proto` method, and it's a useful finding for the slides. Prototypes are built from the Amsterdam samples themselves, so a constant brightness offset between the cities cancels out anyway. Scaling should matter for the methods that use the **Madrid model's** predictions (`recal`, `stack`). Its effect is already visible in zero-shot (0.458 → 0.503). The `v2_lgbm` run compares all four methods.

**Confusion pattern (3.3).** Errors are mostly between **neighbouring** classes (1↔2, 3↔2, 4↔3). That fits the label noise near the class boundaries, and it's a good slide point.

**Skipping the repeated Madrid CV (3.4).** Done: `--skip-cv`.

## 4. Order of runs from now (one at a time; screenshot the `=== RESULT` block each time)

| # | Command | What it does, in plain words | Estimated time |
|---|---|---|---|
| 1 | `%run run_experiment.py --exp v2_lgbm --smoke` | Quick check that LightGBM now trains: new features, small sample. You should see "fitting fold 1" and fold lines appearing every few seconds. | 1–2 min |
| 2 | `%run run_experiment.py --exp v2_lgbm` | **The main experiment.** The new features + LightGBM on all the data, with all 4 transfer methods compared. | 8–15 min (estimate) |
| 3 | `%run run_experiment.py --exp v2_lgbm_cov` | Same, plus the building coverage of each pixel as an extra feature. | 8–15 min |
| 4 | `%run run_experiment.py --exp v2_lgbm_nbr` | Same, plus neighbourhood averages (5×5 pixels around each pixel). | 8–15 min |
| 5 | `%run final.py --smoke` then `%run transfer.py --n 25 --smoke` | Checks that the final-run scripts produce their files (`smoke/models`, `smoke/results`, plot). The numbers don't matter. | 2–3 min |
| 6 | `import bac; bac.summary('results/results.csv')` | Leaderboard of all experiments. Screenshot it and send it to the main chat. The main chat then picks the final settings. | seconds |

If LightGBM still doesn't work, replace `v2_lgbm` with `v2_lgbm --model hgb` in runs 1–4.

**Runtime estimate for LightGBM with 8 threads:** about 20–40 s per model fit. A run has 10 fits for Madrid (5 random + 5 spatial folds) plus 1 final fit; the transfer part takes 1–2 min. That's roughly **6–12 min per experiment**, not verified; the fold timestamps will tell.

Time budget: runs 1–6 should fit comfortably into this afternoon. That leaves Thursday morning for one or two follow-ups and the final run, before the **14:00** stop.

## 5. For the slides (point 4.4)

- **Which method at each n:** we choose the best-scoring method for each n, from the winning experiment's rows in `results/results.csv` (columns `method`, `n`, `f1_mean`, `f1_std`). The brief allows a different method at each n. `final.py --methods "5=…,25=…,…"` then reruns exactly that choice with the fixed seed.
- **Per-draw results:** `results/results.csv` stores the mean and std per experiment/method/n. The F1 of **every single draw** is written by `final.py` to `results/final_draws.csv`, and the slide plot and table come from that final run.
