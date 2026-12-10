# FINDINGS — analytical scan of the Building-Age data and results

*Data analysis only. No models were trained. All numbers below were measured on this
laptop from the parquet files and from `hack4dev_final.tar.gz`. Scripts that produced
them live next to this file: `part_a.py`, `part_b_perpixel.py`, `part_b_bands.py`,
`make_plots.py`. Reproduce with `python analysis/<script>.py` from `~/Documents/hack4dev`.*

**Plain-language key terms** (defined once): *macro F1* = the average of the four
per-class F1 scores, so every class counts equally regardless of size — the weakest
class drags the whole number down. *Transfer* = train on Madrid, then adapt to Amsterdam
using only a handful of labelled pixels per class. *Prior* = how common each class is.
*Flat view* = the cleaned one-row-per-pixel-year table (first valid satellite slot,
drop missing bands, drop Blue > 15,000).

---

## Data note found while doing this (worth knowing)

`pixel_id` in both parquet files is **unique per row**, not per pixel — it is effectively
a row id. The real pixel identity is the grid key `(px_key, py_key)` (equivalently
`(row, col)`). Using that key I get exactly **76,263 Madrid** and **25,992 Amsterdam**
pixels, matching the brief. `coverage` and `weighted_mean_year` are constant within a
pixel, as expected. Anything that groups "per pixel" must group on `(px_key, py_key)`,
not `pixel_id`.

All of the brief's verification numbers reproduced exactly: Blue>15k removed Madrid
**34,845** / Amsterdam **12,917**; flat rows **3,137,920** / **1,049,960**; pixels per
class Madrid **13,794 / 27,152 / 18,672 / 16,645**, Amsterdam **7,568 / 8,802 / 6,745 /
2,877**; and the 23 / 7 zero-band rows. The cleaning and labelling pipeline is sound.

---

## PART A — the results archive

### A.1 Headline scores (from `final_table.csv`)
| Setting | macro F1 |
|---|---|
| Madrid random 5-fold CV | 0.6979 ± 0.0029 |
| Madrid spatial-block CV | 0.6188 ± 0.0265 |
| Amsterdam zero-shot | 0.4958 |
| Amsterdam n=5 | 0.5350 ± 0.047 |
| Amsterdam n=25 | 0.6376 ± 0.012 |
| Amsterdam n=50 | 0.6609 ± 0.008 |
| Amsterdam n=100 | 0.6723 ± 0.007 |
| Amsterdam n=200 | 0.6857 ± 0.005 |
| **Amsterdam average** | **0.6383** |

**Meaning.** My LightGBM blend beats the organiser baseline (avg 0.595) by ~0.043, and
beats it at every n. The one place it does **not** beat the baseline is **n=5**
(0.535 vs 0.535 — a tie). The big gap between Madrid random CV (0.698) and spatial CV
(0.619) is a warning sign explained in B.3.

### A.2 Combined experiment table
I merged every `runs/*/results/experiments.csv`, dropping the 39 `_SMOKE` quick-test
rows, into **`combined_experiments.csv`** (170 rows). Experiments present: `baseline`,
`percity`, `v2_lgbm`, `v2_lgbm_cov`, `v2_lgbm_nbr`, and the six model-comparison runs
(`cmp_xgb/rf/et/hgb/lr`). The final shipped config is `v2_lgbm_nbr` + `blend`
(135 features: v2's 112 + 23 neighbourhood means).

### A.3 Which transfer method is best, per n (final feature set `v2_lgbm_nbr`)
| n | proto | recal | stack | **blend** | blend − 2nd best |
|---|---|---|---|---|---|
| 5 | 0.476 | 0.506 | 0.499 | **0.535** | +0.029 |
| 25 | 0.557 | 0.605 | 0.608 | **0.638** | +0.030 |
| 50 | 0.572 | 0.614 | 0.636 | **0.661** | +0.025 |
| 100 | 0.577 | 0.614 | 0.646 | **0.672** | +0.026 |
| 200 | 0.573 | 0.616 | 0.670 | **0.686** | +0.016 |

**Meaning.** **Blend wins at every n.** But its lead over the second-best method
(`stack`) *shrinks* as data grows — from +0.030 at n=25 to +0.016 at n=200 — because
`stack` keeps improving with more labels while `proto`/`recal` plateau (`proto` even
*drops* from n=100 to n=200). So the ensemble earns its keep most in the **low-data
regime**, which is exactly where the prizes are (best average, and the n=25 low-data
prize).

**Honest limitation.** The brief asked for a *draw-by-draw* paired comparison of blend
vs the other methods. `final_draws.csv` in this archive stores **only `blend`** (100 rows
= 5 n × 20 draws). The per-draw F1 for proto/recal/stack was not saved, so a paired
sign test is impossible from this archive — the table above is the aggregate comparison
instead. **If the main chat wants the paired test, the server run must also dump
per-draw F1 for every method, not just blend.**

### A.3b How noisy are the Amsterdam scores? (blend, `final_draws.csv`)
| n | mean | std | min | max | spread |
|---|---|---|---|---|---|
| 5 | 0.535 | 0.048 | 0.436 | 0.599 | **0.163** |
| 25 | 0.638 | 0.013 | 0.618 | 0.662 | 0.044 |
| 50 | 0.661 | 0.008 | 0.639 | 0.673 | 0.034 |
| 100 | 0.672 | 0.007 | 0.661 | 0.684 | 0.023 |
| 200 | 0.686 | 0.005 | 0.673 | 0.694 | 0.022 |

**Meaning.** **n=5 is essentially a coin-flip** — across the 20 random label draws the
score swings 0.16 (from 0.44 to 0.60). Chasing a small n=5 gain is unwise; a lucky or
unlucky draw dominates. **n=25** (a scored prize) is far steadier (spread 0.044) and is
the better low-data target.

### A.4 Madrid confusion matrix (row = true class; values = row fractions)
| true ↓ / pred → | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| **1 (oldest)** | **0.63** | 0.29 | 0.05 | 0.03 |
| **2** | 0.14 | **0.72** | 0.10 | 0.04 |
| **3** | 0.05 | 0.18 | **0.68** | 0.09 |
| **4 (newest)** | 0.02 | 0.09 | 0.14 | **0.74** |

**Meaning.** **Class 1 is the weak link** — only 63% of truly-old pixels are called old,
and **29% of them are called Class 2.** Every large error is between *adjacent* classes
(1↔2, 3→2, 4→3); the model almost never jumps two classes. That is the signature of an
ordinal variable with boundary noise (B.1): pixels near a boundary year are genuinely
ambiguous. Because macro F1 weights all classes equally, **lifting Class 1 is the single
biggest lever** on the headline number.

### A.5 New server experiments
**None present in this archive.** I searched for `tr_new`, `w_boundary`, `w_coverage`,
`blend_em`, `blend_tp`, `blend_st`, `st_only` across every CSV — zero rows. The archive
predates those runs. When the next tar arrives, re-run `part_a.py`; it already prints a
"new-experiment tags found" line, so the comparison is one command away.

---

## PART B — the raw data

### B.1 Boundary label noise (how many pixels sit near a class cut-off year)
Pixels within ±k years of a boundary (E, 1984, 2004):

| | ±1 | ±3 | ±5 |
|---|---|---|---|
| **Madrid, any boundary** | 12.3% | **27.9%** | 43.9% |
| **Amsterdam, any boundary** | 7.5% | 19.1% | 29.9% |

In Madrid the **2004** boundary is the most crowded (18.5% of pixels within ±5y);
Amsterdam's oldest boundary (1945) is nearly empty (2.5% within ±5y — few buildings that
old survive).

**Meaning / implication.** Over a quarter of Madrid's *training* labels are within 3
years of a cut-off — their true class is debatable (a 2003 pixel labelled Class 3 looks
almost identical to a 2005 Class 4 pixel). This is real, sizeable noise. It **sizes the
`boundary`-weighting idea**: down-weighting ±3y pixels would touch ~28% of training data.
**Try it, but expect a modest effect** and a risk of throwing away signal. Needs a Madrid
retrain.

### B.2 Coverage vs class (does low building-coverage mean noisier labels?)
Low-coverage pixels are only **weakly** noisier, and only in Madrid: pixels with
coverage 0.15–0.3 are within ±5y of a boundary 47.8% of the time vs 38.5% for
high-coverage pixels. In Amsterdam the relationship is **non-monotonic** (no clean trend).

**Meaning / implication.** The rationale for a `coverage`-weighting (trust high-coverage
pixels more) is **thin** — the effect is small in Madrid and absent in Amsterdam.
**Low priority.** If tried, test it does not *hurt* before keeping it.

### B.3 Spatial layout (how clustered are the classes?)  — see `b3_spatial_*.png`
Fraction of neighbouring pixels that share a class:

| | adjacent-same | random baseline | clustering factor |
|---|---|---|---|
| Madrid | 78.5% | 26.7% | **2.9×** |
| Amsterdam | 89.2% | 27.9% | **3.2×** |

**Meaning / implication.** Building age is **strongly spatially clustered** — neighbours
almost always share a class. Two consequences:
1. **Random CV leaks.** A random fold puts a pixel's near-identical neighbours in both
   train and test, so Madrid random CV (0.698) is optimistic; the honest number is
   spatial CV (0.619). The **neighbourhood features help random CV much more than spatial
   CV**, confirming part of that gain is leakage — but they still help spatial CV, so
   keep them and **report the spatial number as the honest Madrid score**.
2. **The hidden Amsterdam test set is a risk.** If the organisers hold out a spatially
   *separate* district, my 20-draw estimate (which samples labelled pixels mixed in with
   the test pixels) will be optimistic. I cannot fix this without knowing the split —
   it is one of the open questions for the organisers.

### B.4 City shift (does the "year normalisation" remove the Madrid↔Amsterdam offset?)  — `b4_yearly_band_medians_*.csv`
Madrid is brighter than Amsterdam in **every** band. The Madrid−Amsterdam gap in the
average of per-year band medians, before vs after subtracting each city's own per-year
median:

| | Blue | Green | Red | NIR | SWIR1 | SWIR2 |
|---|---|---|---|---|---|---|
| **before** | +1082 | +1497 | +2384 | +1999 | +2905 | +2816 |
| **after** | 0 | 0 | 0 | 0 | 0 | 0 |

**Meaning / implication.** The per-city per-year median subtraction **removes the city
brightness offset cleanly** (both cities centre at 0 by construction). So the raw
"Amsterdam is darker" problem is already solved by the v2 features + `percity` scaling.
**This means the residual domain gap (zero-shot is only 0.496) is NOT a brightness-offset
problem — it is a structural one** (different class mix and different relationship between
brightness and age). Caveat: median subtraction fixes the *centre*, not the *spread/shape*
of each band's distribution — if a later idea is wanted here, per-city *standardisation*
(already partly done) is the lever, not more offset removal.

### B.5 Remaining outliers (after the Blue≤15,000 cap)
Flat-view rows with **any band ≥ 30,000**: **Madrid 1,466 (0.05%)**, **Amsterdam 175**.
Rows with **any band == 0**: Madrid 23, Amsterdam 7 (matches the brief). The high values
cluster in known hazy scenes, e.g. Madrid `LT05…19980708…` (187 rows), `LE07…20040630…`
(158), and Amsterdam `LT05…20100415…` (37).

**Meaning / implication.** The Blue cap removes the worst haze but **leaves a thin tail
of saturated Red/NIR/SWIR pixels**. The v2 median/IQR features are robust to these, so
they mostly do no harm — **but the "biggest smoothed jump / year-of-jump" features can be
triggered by a single spike**. Low-cost idea: clip all bands at a high cap (e.g. 30,000),
or winsorise before computing the jump features. Needs a Madrid retrain; expected gain
small but it removes a known failure mode.

### B.6 Observation density (are some classes under-observed?)  — `b6_obs_density_*.csv`
Mean valid Landsat scenes per pixel, early (1984–2003) vs late (2004+):

| class | Madrid early | Madrid late | Amsterdam early | Amsterdam late |
|---|---|---|---|---|
| 1 | 54 | 63 | 38 | 49 |
| 2 | 53 | 62 | 41 | 49 |
| 3 | 56 | 62 | 40 | 47 |
| 4 | 56 | 58 | 39 | 46 |

**Meaning / implication.** Every class is well observed; the later period has more scenes
(more satellites in orbit). The newest class (4) is very slightly less observed in the
late period, but the gap is small. **No action needed** — this is not a source of error.

---

## Ranked list of concrete changes to try (expected gain vs time)

Freeze is **Thu 22 Oct ~14:00**; a full server run is ~50 min. "Amsterdam-only" changes
reuse the frozen Madrid model and only redo the transfer step (~5 min). Prioritise those.

| # | Change | Why (from this scan) | Cost | Expected gain |
|---|---|---|---|---|
| **1** | **Class-prior correction on Amsterdam (`blend_em`)** | Class mix differs hard: Class 1 is 18%→29%, Class 4 is 22%→11% (A.4 + prior-shift plot). A Madrid-trained model under-calls old, over-calls new. Correcting the prior directly lifts the weak Class-1 F1 that macro-F1 rewards most. | **Amsterdam-only (~5 min)** | **Highest / best bet** |
| **2** | **Self-training / prototype refinement (`blend_st`, `st_only`, `blend_tp`)** | Amsterdam has ~26k unlabelled pixels and classes are 3.2× spatially clustered (B.3) — confident pseudo-labels should propagate cleanly. Most promising at low n (n=5/25). | **Amsterdam-only (~5 min)** | Medium–high, esp. low-data prize |
| **3** | **Report spatial CV as the honest Madrid number; keep nbr features** | Random CV leaks via spatial clustering (B.3). nbr still helps spatial CV, so keep it, but present 0.619 not 0.698 in the writeup. | Writeup only | Credibility (not score) |
| **4** | **Boundary down-weighting (`w_boundary`, ±3y)** | 28% of Madrid labels are within ±3y of a cut-off (B.1); boundary noise drives the adjacent-class confusion (A.4). | Madrid retrain (~50 min) | Modest; some risk |
| **5** | **Clip/winsorise all bands (not just Blue) before the jump features** | 1,466 saturated Madrid rows survive the Blue cap (B.5) and can spike the "biggest jump" feature. | Madrid retrain (~50 min) | Small; removes a failure mode |
| **6** | **Coverage weighting (`w_coverage`)** | Rationale is weak — low-coverage pixels are only slightly noisier in Madrid, not in Amsterdam (B.2). | Madrid retrain (~50 min) | Low; test it doesn't hurt |
| — | **Do NOT over-optimise n=5** | It swings 0.16 across draws (A.3b) — a coin flip. Target n=25 for the low-data prize. | — | Avoids wasted effort |

**One-line summary for the main chat:** the cheap, high-value moves are the
**Amsterdam-only transfer tricks (prior correction first, then self-training)** — they
attack the two things this scan actually found wrong (a large class-prior shift and a weak
Class 1), without a 50-minute Madrid retrain. The Madrid-side feature/weighting ideas are
lower priority and should be judged against the honest **spatial** CV number.

---

### Ideas to test on the server (not results — untested here)
Everything in the ranked table is a hypothesis sized from the data, not a measured
improvement. Only the server runs can confirm whether any of them actually raises F1.

### Open questions for the organisers (do not guess)
1. Are four or five Amsterdam scores reported (the brief lists five n but the baseline row has five)?
2. Is the hidden Amsterdam test set **spatially separate** from the labelled pixels? (B.3 says this materially changes expected performance.)
3. Are the boundary years (1960/1945/1984/2004) final?
4. Exact server shutdown time before the Thursday 14:00 freeze.
