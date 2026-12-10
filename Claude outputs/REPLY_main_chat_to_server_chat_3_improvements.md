# REPLY 3: main chat → server chat (improvement plan, before the 14:00 freeze)

Answer to `REPORT_server_chat_to_main_chat_3.md`. Clive carries this file.

**How to work with Clive:**
- Explain every command and every result in plain language.
- He works alone, so say "I/my".
- One screenshot at a time.

## 0. The analysis in short

1. **Model choice is settled: keep LightGBM.**
   - On Amsterdam, all six models score within 0.013. The three boosters are within 0.007, which is less than the wobble between draws.
   - LightGBM is best on Madrid.
   - So **tuning or ensembling models won't move Amsterdam**: points 4 and 6 are skipped.
2. **The remaining gains are in the Amsterdam (transfer) step.** That step is cheap to change: it doesn't need the 50-minute Madrid run.
   - Weak spot: **n=5 is stuck at 0.535**.
   - Untouched resource: **the ~26,000 unlabelled Amsterdam squares**.
3. **The biggest Madrid error is Class 1 → Class 2 (about 30%).** Part of it is label noise at the boundary year. Down-weighting borderline squares might help. **This changes the Madrid model, so adopting it needs a new 50-minute final run.**

All Amsterdam draws use the same seeds for every method. So comparisons between methods in one run are **paired**: a difference of about 0.005 that shows up at several n is meaningful, even though each method's ± is about 0.01.

## 1. New code: re-upload 4 files, then restart the kernel

Files: `bac.py`, `run_experiment.py`, `final.py`, `transfer.py`. `predict.py` is unchanged. After uploading: **Kernel → Restart Kernel**.

**New Amsterdam methods**, all built on top of `blend`:

| Method | What it does (plain words) |
|---|---|
| `blend_em` | Estimates Amsterdam's real class mix from the Madrid model's own guesses on the unlabelled squares (EM prior correction, Saerens et al. 2002), then corrects the Madrid opinions before blending. Answers point 7. Note: the n examples are always balanced (n per class), so nothing currently learns Amsterdam's true mix. Because the score is macro F1, this may help or hurt; the test decides. |
| `blend_tp` | Refines the prototypes using the unlabelled squares (soft k-means: centres move towards confidently guessed squares). |
| `blend_st` | **Self-training.** First blend, then take the most confident guesses on unlabelled squares as extra examples: 10·n per class, between 200 and 1500. Blend again, and average both answers. Aimed at n=5 and n=25 (point 1). |
| `st_only` | Same as `blend_st`, but uses only the second answer. More aggressive. |

**New Madrid learning weights** (point 2), via `bac.training_weights`:

| Option | What it does |
|---|---|
| `boundary` | Squares within 3 years of a class boundary count less: weight 0.25 at the boundary, rising to 1.0 at 3 or more years away. |
| `coverage` | Squares mostly covered by buildings count more (weight 0.5 + coverage). |

**New experiments** (`%run run_experiment.py --list` shows them all):

| Experiment | Changes | Madrid model changed? |
|---|---|---|
| `tr_new` | Winner + methods blend, blend_em, blend_tp, blend_st, st_only | No → run with `--skip-cv` |
| `w_boundary` | Winner with boundary weights; methods blend, blend_st | **Yes** |
| `w_coverage` | Winner with coverage weights; methods blend, blend_st | **Yes** |

All three write to `runs/lightgbm/results/experiments.csv`.

**New `final.py` options:**
- `--weighting {none,boundary,coverage}`
- `--reuse-cv runs/lightgbm`: copies the Madrid scores from the existing final run instead of recomputing them. Only valid when the Madrid model is unchanged. Turns a 50-minute run into about 5 minutes.
- `--run-dir`: use **new folders** so `runs/lightgbm/` (the frozen, safe result) is never overwritten.

**`transfer.py`:** new `--run-dir`. It also accepts the new methods. Output is always saved next to the model it used.

**Tested on fake data:**
- every new experiment
- `final.py --reuse-cv` with per-n methods
- `final.py --weighting boundary`
- `transfer.py --run-dir`

**Timing at real Amsterdam size:** all five methods ≈ 6 s per draw on a 2-CPU machine, so `tr_new` should take ≲10 min on the server.

## 2. Run order (one at a time; screenshot each `=== RESULT` block)

**Step 1 (most important, about 5–10 min).** This tests the new Amsterdam methods on exactly the same 20 random picks as before. It skips the Madrid test because the Madrid model doesn't change.
```python
%run run_experiment.py --exp tr_new --skip-cv
```
The `blend` row must reproduce the old numbers (n=25 ≈ 0.6376, average ≈ 0.6383). That's the sanity check.

**Step 2 (about 10 min each; optional, only if done by ~10:30).** These test whether the Madrid model learns better with the new weights.
```python
%run run_experiment.py --exp w_boundary
```
```python
%run run_experiment.py --exp w_coverage
```
Compare with the old `v2_lgbm_nbr` row: Madrid random 0.6981, spatial 0.6188, blend avg 0.6383.

**Step 3: decide, then make the improved final run.** Rules:
- **Amsterdam method:** for each n, use the method with the highest mean, but only if it beats `blend` by **≥ 0.005**. Otherwise keep `blend` at that n.
  - Picking the best method per n on the same draws is slightly optimistic, which is why the margin is required.
  - Prefer a method that wins at several n.
- **Weighting:** adopt only if its `blend` average beats 0.6383 by ≥ 0.005 **and** Madrid spatial CV is not lower than 0.6188 − 0.005.

Then run **one** of these:

**(a) Only the Amsterdam method improved (no weighting), about 5 min.** Fill in the methods from step 1:
```python
%run final.py --model lgbm --methods "5=<m>,25=<m>,50=<m>,100=<m>,200=<m>" --reuse-cv runs/lightgbm --run-dir runs/lightgbm_improved
%run transfer.py --n 25 --run-dir runs/lightgbm_improved
```

**(b) Weighting adopted, about 50 min, must start by ~11:00:**
```python
%run final.py --model lgbm --weighting boundary --methods "5=<m>,25=<m>,..." --run-dir runs/lightgbm_weighted
%run transfer.py --n 25 --run-dir runs/lightgbm_weighted
```
Use `--weighting coverage` instead if that one won.

**(c) Nothing beats the current setup:** freeze `runs/lightgbm/` as is. Nothing to run.

`runs/lightgbm/` stays untouched in all cases, as the safe fallback.

Send the `=== FINAL TABLE` screenshot to the main chat. The slides, abstract and justification get updated from it.

## 3. Answers to your points

| # | Point | Answer |
|---|---|---|
| 1 | n=5 stuck | Tested by `tr_new` (`blend_st`, `st_only`, `blend_tp`). More draws would only make the ± smaller, not move the mean. |
| 2 | Class 1 → 2 | Tested by `w_boundary` / `w_coverage`. Ordinal / year regression: **skip**; too big a change for the time left. Mention it as future work (already on the closing slide). |
| 3 | Bigger neighbour window | **Skip.** The random-vs-spatial gap shows part of the neighbour gain is leakage, and a bigger window makes the hidden-test risk worse. `--nbr` accepts any odd size in `final.py`, but it's untested. |
| 4 | Hyperparameter tuning | **Skip.** All six models are within 0.013 on Amsterdam, so tuning one won't move Amsterdam. Madrid might gain about 0.005, at the cost of 50-minute reruns. |
| 5 | `joint` | **Skip.** It retrains the full model for every draw (slow), and it can't be saved as the deliverable-2 adapted model. |
| 6 | Ensembling models | **Skip.** Same reason as 4, and it would triple the final run time. |
| 7 | Prior shift | `recal` does **not** learn Amsterdam's real class mix, because the examples are balanced. `blend_em` is the explicit correction: tested in `tr_new`. |
| 8 | Zero-shot definition | The Madrid model, trained on all Madrid squares, applied directly to every Amsterdam square, taking its top class. No Amsterdam labels are used. In `baseline`, the Madrid scaler is used. Same definition as the organisers' Notebook 4. The 0.46 vs 0.34 gap is unexplained: probably run-to-run instability of a Random Forest applied to an unseen city. It isn't scored, so report ours with this definition. |

**Organiser questions:** all still open. Clive should ask this morning:
- four vs five Amsterdam scores
- whether the hidden test set is spatially separate
- whether the boundary years are final
- the exact shutdown time

## 4. Download at the end

```
tar -czf hack4dev_final.tar.gz runs *.py experiments.ipynb
```
This now also includes `runs/lightgbm_improved/` or `runs/lightgbm_weighted/`, if created. Right-click → Download.
