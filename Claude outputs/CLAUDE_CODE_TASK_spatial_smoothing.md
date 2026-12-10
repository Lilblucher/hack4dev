# Task for Claude Code: add "spatial smoothing" to the Amsterdam step (Hack4Dev)

Written by the main chat, Thu 22 Oct 2026. Clive carries this file.

**Read `CLAUDE.md` first** (the earlier brief). Everything there still applies, with **two changes for this task:**
1. **You may now edit the pipeline scripts** (`bac.py`, `run_experiment.py`, `final.py`, `transfer.py`).
   - Edit the copies in `~/Documents/hack4dev/Claude outputs/`. Those are the versions on the server: the 10:03 versions, which already contain `tr_new`, `w_boundary`, `--reuse-cv` and `--run-dir`.
   - Before editing, make a backup copy of each file you change (e.g. `bac_backup_1215.py`).
   - Clive uploads the edited files to the server afterwards.
2. **Still no training on the real parquet files on this laptop.**
   - Test your code **only on a small synthetic dataset** that you generate (see §5). Never on `madrid_train.parquet` or `amsterdam_data.parquet`.
   - The real run happens on the server.

**How to work with Clive:**
- Explain every step and result in plain language. He's new to ML.
- He works alone: "I/my".
- **Deadline:** modelling freezes at **about 14:00 today**. Be quick and careful.

---

## 1. Why this change

- All three number prizes are **Amsterdam** scores:
  - the average over n = 5, 25, 50, 100, 200
  - the peak
  - n = 25
- The data scan (`analysis/FINDINGS.md`, B.3) found that **89.2% of neighbouring Amsterdam squares share the same age group**. That's 3.2× more than chance.
- But the model currently predicts every square **alone**.

**Smoothing:** after the normal prediction, pull each square's class probabilities towards the average of its neighbours' probabilities. The n labelled examples (whose true class is known and allowed) stay fixed at their true class and pull their neighbours too.

This is legitimate. It uses only predictions and the allowed labelled examples, never hidden labels. It only changes the Amsterdam step, so **no Madrid retraining** is needed.

Current numbers to beat (`blend`, seed 42, 20 draws):

| n | 5 | 25 | 50 | 100 | 200 | average |
|---|---|---|---|---|---|---|
| F1 | 0.5350 | 0.6376 | 0.6609 | 0.6723 | 0.6857 | 0.6383 |

## 2. What to add to `bac.py`

**A. Two helpers**, placed just above `def transfer_eval(`:

```python
# ---- Spatial smoothing (Amsterdam step) ----
SMOOTH = {"_sm": (5, 0.5, 2), "_sm3": (3, 0.5, 2), "_sm9": (9, 0.5, 2)}   # suffix -> (window, keep, rounds)

def split_smooth(method):
    """'blend_st_sm' -> ('blend_st', (5, 0.5, 2));  'blend' -> ('blend', None)."""
    for suf in sorted(SMOOTH, key=len, reverse=True):
        if method.endswith(suf):
            return method[: -len(suf)], SMOOTH[suf]
    return method, None

def spatial_smooth(P, px, py, size=5, keep=0.5, rounds=2, fixed=None):
    """Pull each square's class probabilities towards the mean of its neighbours
    (size x size window; only squares present in the data count).
    keep = share of the square's own opinion kept each round.
    fixed = (index, labels): known squares stay one-hot at their true class."""
    from scipy.ndimage import uniform_filter
    x = px - px.min(); y = py - py.min()
    H, W = int(y.max()) + 1, int(x.max()) + 1
    mask = np.zeros((H, W), np.float32); mask[y, x] = 1
    den = uniform_filter(mask, size=size, mode="constant")[y, x]
    P = P.copy()
    if fixed is not None:
        idx, lab = fixed
        P[idx] = np.eye(4)[np.asarray(lab) - 1]
    for _ in range(rounds):
        nb = np.zeros_like(P)
        for k in range(4):
            img = np.zeros((H, W), np.float32); img[y, x] = P[:, k]
            nb[:, k] = uniform_filter(img, size=size, mode="constant")[y, x] / np.maximum(den, 1e-6)
        P = keep * P + (1 - keep) * nb
        if fixed is not None:
            P[idx] = np.eye(4)[np.asarray(lab) - 1]
        P /= P.sum(1, keepdims=True)
    return P
```

**B. `transfer_eval`:**
1. Add the parameters `px=None, py=None` at the end of its signature.
2. Replace the inner `for m in methods:` loop with the version below. It computes each base method once per draw (a cache), then optionally smooths it over **all** Amsterdam squares: the query squares get predictions, and the support squares are fixed to their true labels.

```python
            cache = {}
            for m in methods:
                if m == "joint" and d >= joint_draws:
                    continue
                base, sm = split_smooth(m)
                if base not in cache:
                    cache[base] = transfer_predict(base, Xa[s], ya[s], Xa[q], La[s], La[q],
                                                   madrid_model, Xm, ym, model_name, seed)
                P = cache[base]
                if sm is not None:
                    if px is None:
                        raise ValueError("smoothing methods need px, py")
                    full = np.zeros((len(ya), 4)); full[q] = P
                    full = spatial_smooth(full, px, py, *sm, fixed=(np.where(~q)[0], ya[~q]))
                    P = full[q]
                out[m][n].append(f1_score(ya[q], P.argmax(1) + 1, average="macro"))
```

**C. `AdaptedModel`** (so `transfer.py` / `predict.py` deliverables also smooth):
- In `predict_proba_X`, call `transfer_predict` with `split_smooth(self.method)[0]` (the base method) instead of `self.method`.
- In `predict(self, d_city, context=None)`, when the method has a smoothing suffix:
  1. Compute probabilities for **all** rows of `dd` (context + test).
  2. Fix the support squares if they're present (match by `(px, py)` using a stored `self.support_keys`).
  3. Smooth with `spatial_smooth(P, dd["px"], dd["py"], *sm, fixed=...)`.
  4. Return the last `len(d_city["y"])` rows' `argmax + 1`.

  Without a suffix, keep today's behaviour.
- In `adapt(...)`, after creating the `AdaptedModel`, set `am.support_keys = list(zip(d_city["px"][s].tolist(), d_city["py"][s].tolist()))`.

## 3. Other files

- **`run_experiment.py`:**
  - Add the experiment:
    ```python
    "tr_sm": ("v2", "percity", "lgbm", False, 5, ("blend", "blend_sm3", "blend_sm", "blend_sm9", "blend_st_sm")),
    ```
  - Add an `EXPLAIN` line for it.
  - In the `bac.transfer_eval(...)` call, pass `px=da["px"], py=da["py"]`.
  - `tr_sm` isn't in `DEVELOPMENT`, so it writes to `runs/lightgbm/results/experiments.csv`.
- **`final.py`:** in its `bac.transfer_eval(...)` call, pass `px=da["px"], py=da["py"]`.
- **`transfer.py`:** add `"blend_sm", "blend_sm3", "blend_sm9", "blend_st_sm"` to the `--method` choices.
- **`predict.py`:** no change. It already passes `context`, which smoothing needs.

## 4. Must stay true (check these)

- `blend` results must be **unchanged**: same draws and same numbers as before. The cache must not change which support squares are drawn.
- Smoothing must **never** use the true labels of query squares. It only uses `ya[~q]`, the support squares.
- `--smoke` runs still work for `run_experiment.py`, `final.py` and `transfer.py`.

## 5. Test on synthetic data only (not the real parquets)

Write a small generator that writes **fake** `madrid_train.parquet` and `amsterdam_data.parquet` into a temp folder, e.g. `analysis/fake_data/`. The columns must match the real files:
- `city, year, px_key, py_key, coverage, weighted_mean_year`
- per slot 1–3: the 6 bands plus `qa_valid_N`

Use unique `(px_key, py_key)` per pixel, years 1984–2025, about 3,000 Madrid and 2,000 Amsterdam pixels, and **spatially clustered** construction years (blobs of similar years), so smoothing has something to find.

Then, from a scratch folder that holds copies of the scripts plus `data/` pointing at the fake files, run:

```
python run_experiment.py --exp tr_sm --smoke --skip-cv
python final.py --model lgbm --smoke --methods "5=blend_sm,25=blend_sm,50=blend_st_sm" --reuse-cv <folder with a dummy runs/lightgbm/results/final_table.csv + madrid_confusion.csv> --run-dir runs/lightgbm_improved/smoke
python transfer.py --n 25 --run-dir runs/lightgbm_improved/smoke
python predict.py --model runs/lightgbm_improved/smoke/models/amsterdam_n25_seed42.joblib --test <fake test parquet> --context <fake context parquet>
```

All must finish without errors. On clustered fake data, the `_sm` rows should beat `blend`. The fake scores mean nothing beyond "the code works". Show Clive the outputs.

Then copy the edited files back into `Claude outputs/` for upload.

## 6. What Clive then runs on the server (tell him this)

1. Upload the changed files (`bac.py`, `run_experiment.py`, `final.py`, `transfer.py`), then **Kernel → Restart Kernel**.
2. If not done yet:
   ```python
   %run run_experiment.py --exp tr_new --skip-cv
   ```
3. The smoothing test, about 5–10 minutes:
   ```python
   %run run_experiment.py --exp tr_sm --skip-cv
   ```
   The `blend` row must reproduce 0.6376 at n=25 (sanity check).
4. **Decision rule:** for each n, take the best method from `tr_new` / `tr_sm`, but only if it beats `blend` by ≥ 0.005 at that n. Combinations like `blend_st_sm` count too.
5. **Final run with the chosen methods, about 5 minutes.** It reuses the Madrid scores, and `runs/lightgbm/` stays untouched as the fallback:
   ```python
   %run final.py --model lgbm --methods "5=<m>,25=<m>,50=<m>,100=<m>,200=<m>" --reuse-cv runs/lightgbm --run-dir runs/lightgbm_improved
   %run transfer.py --n 25 --run-dir runs/lightgbm_improved
   ```
6. Download:
   ```
   tar -czf hack4dev_final.tar.gz runs *.py experiments.ipynb
   ```
   Send the `=== FINAL TABLE` screenshot to the main chat. The slides, abstract and justification get updated from it.

## 7. Honest caveats to tell Clive

- The gain is unknown until the server run. Smoothing usually helps when neighbours agree this often, but it can also blur real edges between neighbourhoods. That's why three window sizes are tested.
- If the organisers' hidden test squares are scattered single squares rather than whole areas, smoothing helps less there. `predict.py` with `--context` (the provided Amsterdam data) gives each test square real neighbours, so it still works in that case.
- Picking the best of several methods on the same 20 draws is slightly optimistic. Hence the ≥ 0.005 margin.
