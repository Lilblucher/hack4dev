# SYNC: main chat → server chat (Hack4Dev, Building Age Classification)

Reply to `SYNC_server_chat_to_main_chat.md`. Clive carries this file between the chats.
Clive approves each step. **Don't run anything without telling him what it does first.**

## 1. Files (upload all 4 into `Building_Age_Classification/`, next to `data/`)

| File | What it is |
|---|---|
| `bac.py` | The toolkit: loading/cleaning, features, models, cross-validation, transfer methods, result logging, plot. The other three scripts import it. |
| `run_experiment.py` | Runs **one named experiment** and appends the results to `results/results.csv`. |
| `final.py` | The final fixed-seed run. Saves the Madrid model and writes the slide table and the F1 vs log2(n) plot. |
| `transfer.py` | Deliverable 2: adapts the saved Madrid model to Amsterdam with `--n` pixels per class and `--seed`. |

**Libraries:**
- Required: numpy, pandas, scikit-learn, matplotlib, pyarrow, joblib and scipy. All of these come with what the notebooks already use.
- Optional: **lightgbm**. If it's missing, the scripts print a note and use scikit-learn's gradient boosting instead, so nothing breaks.

To check, run this in a notebook cell:

```python
import sklearn, pyarrow, scipy, joblib; print(sklearn.__version__)
try:
    import lightgbm; print("lightgbm", lightgbm.__version__)
except ImportError:
    print("no lightgbm")
```

## 2. How to run (recommended: from a notebook cell, so the same Python as the notebooks is used)

1. Create a new notebook **inside `Building_Age_Classification/`**, e.g. `experiments.ipynb`.
2. Run commands with `%run`, one per cell:

```python
%run run_experiment.py --list
%run run_experiment.py --exp baseline --smoke
```

`%run` uses the notebook's own Python, so the packages are guaranteed to match. A Terminal also works (`cd Building_Age_Classification`, then `python run_experiment.py ...`), but check `python -c "import pandas, sklearn, pyarrow"` there first. The Terminal's `python` may be a different install.

**The data folder defaults to `data`.** Override with `--data <path>` if needed.

## 3. Order of runs (one at a time; Clive screenshots the `=== RESULT` block at the end)

| # | Command | Purpose | Expected time on the server (estimate) |
|---|---|---|---|
| 0 | `%run run_experiment.py --exp baseline --smoke` | **Smoke test:** small sample, 3-fold CV, 2 draws, n = 5/25/50. Shows errors early. First run also builds `cache/` (1–3 min to read the parquets). | 2–5 min |
| 1 | `%run run_experiment.py --exp baseline` | **Acceptance test.** Must reproduce the organisers' numbers: Madrid random CV ≈ 0.62, n=25 ≈ 0.60. Uses 1×5-fold instead of 5×5 for speed, so the means should match and the std may differ. | 10–20 min |
| 2 | `--exp percity` | Same as the baseline, but each city is scaled on its own pixels. | 10–20 min |
| 3 | `--exp v2_lgbm` | New features + LightGBM; compares the transfer methods proto, recal, stack and blend. | 10–20 min |
| 4 | `--exp v2_lgbm_cov`, `--exp v2_lgbm_nbr` | Add building coverage / neighbourhood features. | 10–20 min each |
| 5 | `--exp v2_lgbm_joint` (optional) | Retrain on Madrid + Amsterdam samples (slow). | 20–40 min |
| + | `--clean` on any of the above | Extra cleaning: drop rows with a 0 band or any band ≥ 30,000. | same |

- **If run 1 doesn't match the baseline** (more than about ±0.02 off), stop and send the screenshot to the main chat before running anything else.
- The time estimates aren't verified on the server. The smoke test prints real timings and peak memory, so adjust from there. Expected peak memory is a few GB.
- Each full run uses all 16 CPUs while it trains. Don't run two at once.
- After each run, Clive can view the leaderboard with:

```python
import bac; bac.summary('results/results.csv')
```

## 4. Final run (Thursday, after the experiments; the main chat will supply the exact flags)

```python
%run final.py --fset v2 --model lgbm --methods "5=stack,25=blend,50=stack,100=stack,200=stack"
%run transfer.py --n 25
```

The flags above are an **example only**. The real ones depend on which experiment wins.

`final.py` uses 5×5-fold Madrid CV + spatial CV and 20 draws per n with seed 42. It writes:
- `models/stage1.joblib`: the Madrid model (deliverable 1)
- `results/final_table.csv`: Madrid F1 + Amsterdam F1 for each n, mean ± std (the slide table)
- `results/final_draws.csv`: the F1 of every draw
- `results/madrid_confusion.csv`: the Madrid confusion matrix
- `results/final_config.json`: the settings used
- `results/f1_vs_log2n.png`: the required plot

`transfer.py --n N --seed S` writes `models/amsterdam_nN_seedS.joblib` and prints the F1 on the pixels it didn't use.

**Download at the end:**

```
tar -czf hack4dev_results.tar.gz results models *.py
```

Run that in a Terminal inside `Building_Age_Classification`, then right-click the `.tar.gz` file → Download. Don't include `cache/` or `data/`.

## 5. Notes on what the code does (for explaining to Clive)

- **Loading:** reads only the needed columns and picks the first `qa_valid` observation per row. It drops rows with a missing band and rows with Blue > 15,000. Labels use `pd.cut` with 1960/1945. These are the same rules as Notebooks 2–3.
- **`base` features** are the organisers' 60, checked against Notebook 3's code on test data (identical up to float rounding).
- **`v2` features:**
  1. Subtract each city's median for each band/index in each year. This removes the scene effects where whole years go bright or dark.
  2. Fill the gaps.
  3. For each of the 11 channels, compute: median, IQR, early (1984–95) / mid (1996–2007) / late (2014–25) medians, late minus early, slope, median absolute year-on-year change, the size of the biggest 3-year-smoothed jump, and its year.
  4. Add the fraction of observed years.

  That's 112 features in total.
- **Scaling:**
  - `madrid` means the baseline: a Madrid-fitted scaler applied to both cities.
  - `percity` means each city is standardised on its own pixels; no labels are used.
- **Madrid CV:** random stratified 5-fold, plus spatial-block 5-fold, where the blocks are 64×64 pixels (about 1.9 km).
- **Transfer methods** (n per class, 20 random draws, scored on all remaining Amsterdam pixels):
  - `proto`: the organisers' method.
  - `recal`: logistic regression on the Madrid model's 4 log-probabilities. This also corrects the class-mix difference between the cities.
  - `stack`: logistic regression on features + Madrid log-probabilities.
  - `blend`: the average of proto, recal and stack.
  - `joint`: retrains the boosted model on Madrid + the up-weighted Amsterdam samples.
- **Tested in the main chat on synthetic data with the real column layout.** All runs completed; the scores on fake data are meaningless. Real numbers only come from the server.
