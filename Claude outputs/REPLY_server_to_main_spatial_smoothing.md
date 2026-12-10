# Main chat → server/testing chat: spatial smoothing (last improvement before the freeze)

Written by the main chat, Thu 22 Oct 2026. Clive carries this file.

**Context for the server chat:**
- Clive works alone, so use "I/my", never "we".
- Explain each step in plain language. He's new to ML.
- **Modelling freezes at about 14:00 today.** Keep it tight.
- **Claude Code on his laptop writes the code changes.** Your job: guide the upload, the runs, and reading the results. Don't rewrite the scripts here. If something breaks, send the error back to Claude Code (via Clive).
- `runs/lightgbm/` is the frozen fallback. **Don't touch it.** New results go to `runs/lightgbm_improved/`.

---

## 1. The idea in plain words

- The data scan found that **89% of neighbouring Amsterdam squares are in the same age group**. Buildings of one era sit together in whole neighbourhoods.
- Today the model judges every square **on its own**.
- **Smoothing** adds one step after the normal prediction: each square's answer gets nudged towards what its neighbours are predicted to be. The few labelled squares (whose true age is allowed to be known) stay fixed and pull their neighbours too.
- It only changes the Amsterdam step. **No Madrid retraining**, and it never looks at hidden answers.

**New method names** (all built on top of `blend`):

| Method | Meaning |
|---|---|
| `blend_sm3` | smoothing with a small neighbourhood (3×3 squares) |
| `blend_sm` | medium neighbourhood (5×5) |
| `blend_sm9` | large neighbourhood (9×9) |
| `blend_st_sm` | `blend_st` (self-training, from `tr_new`) + 5×5 smoothing |

## 2. Numbers to beat (current `blend`, seed 42, 20 draws)

| n | 5 | 25 | 50 | 100 | 200 | average |
|---|---|---|---|---|---|---|
| F1 | 0.5350 | 0.6376 | 0.6609 | 0.6723 | 0.6857 | 0.6383 |

## 3. Steps on the server

**Step 1: upload.**
- Upload the files Claude Code changed from `~/Documents/hack4dev/Claude outputs/`. Normally that's `bac.py`, `run_experiment.py`, `final.py` and `transfer.py`.
- Overwrite the old ones in `Building_Age_Classification/`.
- Then **Kernel → Restart Kernel**. Without the restart, Python keeps the old `bac.py`.

**Step 2: quick code check (about 1 minute).**
```python
%run run_experiment.py --exp tr_sm --smoke --skip-cv
```
It must finish without errors. The scores mean nothing.

**Step 3: `tr_new`** (skip if it already ran today, about 5–10 minutes):
```python
%run run_experiment.py --exp tr_new --skip-cv
```

**Step 4: the smoothing test (about 5–10 minutes).**
```python
%run run_experiment.py --exp tr_sm --skip-cv
```
- **Sanity check:** the `blend` row must show **0.6376 at n=25** (±0.0001). If it doesn't, stop. Something changed the draws, so send the output to Claude Code.

**Step 5: pick the method for each n (the ≥0.005 rule).**
- For each n, look at all rows from `tr_new` and `tr_sm`.
- Take the best one **only if it beats `blend` by at least 0.005 at that n**. Otherwise keep `blend` for that n.
- Example: if at n=25 `blend_sm` gets 0.6512 and `blend` gets 0.6376, the gap is 0.0136, so use `blend_sm`.
- Different n can use different methods.
- Why the margin: picking the best of many methods on the same 20 draws flatters the winner a little. 0.005 protects against picking noise.

**Step 6: final run (about 5 minutes).** It reuses the Madrid scores from `runs/lightgbm`. Fill in your choices:
```python
%run final.py --model lgbm --methods "5=<m>,25=<m>,50=<m>,100=<m>,200=<m>" --reuse-cv runs/lightgbm --run-dir runs/lightgbm_improved
%run transfer.py --n 25 --run-dir runs/lightgbm_improved
```
- If **nothing** passes the 0.005 rule, skip this step. The final stays `runs/lightgbm/` and that's fine.

**Step 7: save and download.** In the Terminal, inside `Building_Age_Classification`:
```
tar -czf hack4dev_final.tar.gz runs *.py experiments.ipynb
```

## 4. What to send back to the main chat

1. A screenshot of the `tr_sm` (and `tr_new`) results table.
2. The methods chosen per n.
3. A screenshot of the `=== FINAL TABLE` from Step 6.
4. The n=25 F1 line from `transfer.py`.

The main chat then updates the slides, abstract, justification and PDF with the new numbers.

## 5. If something goes wrong

| Problem | Fix |
|---|---|
| `Unknown experiment tr_sm` / `unknown method blend_sm` | The new files weren't uploaded, or the kernel wasn't restarted. |
| `smoothing methods need px, py` | `run_experiment.py`/`final.py` is the old version. Re-upload it. |
| `No module named scipy` | Run `%pip install scipy`, then restart the kernel. (It's normally installed.) |
| Any other error | Screenshot it and send it to Claude Code. Don't patch it here. |
| It's past ~13:30 and nothing is working | Stop. Use `runs/lightgbm/` as the final. The presentation is solid with it. |

## 6. Honest expectations

- The gain is unknown until this run. When neighbours agree this often, smoothing usually helps, but it can blur real edges between neighbourhoods. That's why three sizes are tested.
- If the organisers' hidden test squares are scattered singles, smoothing helps less. `predict.py --context` gives each test square its real Amsterdam neighbours, so it still works there.
