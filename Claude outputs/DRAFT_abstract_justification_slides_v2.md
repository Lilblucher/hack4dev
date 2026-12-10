# Hack4Dev: Building Age Classification (Clive Moono)
## Drafts v2: abstract, written justification, slide outline (IMPROVED FINAL)

**Status of the numbers: FINAL (improved).** These come from `runs/lightgbm_improved` (`final.py`, seed 42, Thu 22 Oct, about 13:10), and I checked them against `final_table.csv`.

- **Madrid** (unchanged): 0.6979 ± 0.0029 random CV, 0.6188 ± 0.0265 spatial CV.
- **Amsterdam:** 0.5619 / 0.6685 / 0.6926 / 0.7067 / 0.7190 for n = 5 / 25 / 50 / 100 / 200; **average 0.6697**; zero-shot 0.4958.
- **Methods per n:** 5, 25, 50 = blend + self-training + smoothing; 100 = blend + smoothing (9×9 window); 200 = blend + smoothing (5×5).
- **Fallback:** `runs/lightgbm` (blend only, average 0.6383).

---

## 1. Abstract (max 150 words; this draft: 147)

I classify the construction age of buildings (four classes) from 40 years of Landsat time series, training on Madrid and adapting to Amsterdam with few labels. Subtracting each city's yearly median reflectance removes scene-wide effects; each pixel's history is then summarised with robust statistics, the timing and size of its largest change, and its neighbourhood's average. A class-balanced LightGBM model reaches Madrid macro F1 0.698 (0.619 with spatially separated folds) against the baseline's 0.628. For Amsterdam I blend Amsterdam prototypes, the Madrid model recalibrated to Amsterdam's class mix, and a regularised classifier. Because 89% of neighbouring Amsterdam pixels share an age class, I then pull each pixel's prediction towards its neighbours', keeping labelled pixels fixed; with few labels, confident unlabelled pixels are first added as extra examples. Amsterdam F1 at 25 labels per class rises from 0.600 to 0.669; averaged over 5–200 labels, from 0.595 to 0.670.

---

## 2. Written justification (max 300 words; this draft: 282)

**Model design.** Landsat reflectance changes every year for reasons unrelated to buildings (sensor changes, haze, season); these swings were as large as the differences between classes. I subtract each city's yearly median per band, then turn each pixel's 42-year series into 112 robust features (medians, spreads, early/mid/late levels, trend, size and year of the largest jump) plus 23 neighbourhood averages. A class-balanced LightGBM model replaces the Random Forest.

**Transfer strategy.** Three steps.

1. Blend: average Amsterdam prototypes, the Madrid model recalibrated to Amsterdam's class mix (Class 4 is 22% of Madrid but 11% of Amsterdam), and a regularised logistic regression.
2. Spatial smoothing: buildings of one era cluster, and 89% of neighbouring Amsterdam pixels share a class. Each pixel's probabilities are pulled halfway towards its neighbours' average, twice, with labelled pixels held at their true class. Only predictions and the permitted labels are used.
3. For n ≤ 50, self-training first adds confidently predicted unlabelled pixels as extra examples.

**Interpreting the F1 scores.** Amsterdam F1 is 0.562, 0.669, 0.693, 0.707, 0.719 for n = 5, 25, 50, 100, 200 (baseline 0.535–0.614). Smoothing added about +0.03 for n ≥ 25; self-training helped only with few labels, which is why it is used only there. Errors are mostly between adjacent classes, consistent with labels that average several buildings near class boundaries.

**Honest caveats.** I picked the best of five transfer variants per n on the same 20 draws, so figures are slightly optimistic; the gains are about three times the draw spread. Smoothing helps less if test pixels lack neighbours; predict.py supplies the provided Amsterdam pixels as context. n = 5 stays noisy (±0.04). Random CV overstates Madrid (neighbour leakage); spatial-block CV gives 0.619.

---

## 3. Results table (required slide)

| Setting | Baseline | Mine |
|---|---|---|
| Madrid random CV | 0.628 ± 0.004 | 0.698 ± 0.003 |
| Madrid spatial CV | 0.579 ± 0.024 | 0.619 ± 0.027 |
| Amsterdam n=5 | 0.535 ± 0.049 | 0.562 ± 0.042 |
| Amsterdam n=25 | 0.600 ± 0.017 | **0.669 ± 0.009** |
| Amsterdam n=50 | 0.613 ± 0.008 | 0.693 ± 0.006 |
| Amsterdam n=100 | 0.614 ± 0.008 | 0.707 ± 0.006 |
| Amsterdam n=200 | 0.613 ± 0.004 | **0.719 ± 0.005** (peak) |
| Average over n | 0.595 | **0.670** |

± = standard deviation over 20 random draws of the labelled pixels (Amsterdam) or over the cross-validation folds (Madrid).

## 4. What each step added in Amsterdam (macro F1, same 20 draws)

| Step | n=5 | n=25 | n=50 | n=100 | n=200 | avg |
|---|---|---|---|---|---|---|
| Madrid model as-is (zero-shot) | 0.496 | 0.496 | 0.496 | 0.496 | 0.496 | 0.496 |
| + blend transfer | 0.535 | 0.638 | 0.661 | 0.672 | 0.686 | 0.638 |
| + neighbour smoothing (5×5) | 0.548 | 0.664 | 0.689 | 0.706 | 0.719 | 0.665 |
| + self-training, then smoothing | 0.562 | 0.669 | 0.693 | 0.706 | 0.714 | 0.669 |

**How to read it:**
- Smoothing gives the big jump, about +0.03 once there are 25 or more labels.
- Self-training only helps with few labels; at n=200 it hurts slightly.
- So the final uses it only for n ≤ 50.

## 5. Model comparison (accuracy = share of squares put in the right age group)

| Model | Madrid accuracy | Madrid F1 | Amsterdam avg accuracy | Amsterdam avg F1 |
|---|---|---|---|---|
| LightGBM (chosen) | 0.701 | 0.698 | 0.645 | 0.638 |
| XGBoost | 0.692 | 0.690 | 0.647 | 0.640 |
| Random Forest | 0.679 | 0.674 | 0.640 | 0.630 |

The comparison uses blend transfer, before smoothing. The choice of model barely matters for Amsterdam (within 0.01). The transfer method made the real difference. I kept LightGBM because it was best on Madrid and fastest.

## 6. Slide talking points that changed

- **Main message:** "Buildings of the same age sit together. 89% of neighbouring Amsterdam squares share an age group, so I let each square listen to its neighbours."
- **Speaker tip:** "0.669 at n = 25 means that with 100 labelled Amsterdam squares I beat the organisers' baseline using 800 (0.614 at n = 200)."
- **Caveats to say out loud:**
  - The method per n was picked on the same draws, so I quote "about +0.03".
  - Smoothing needs neighbouring squares.
  - The Amsterdam n=200 score being above the Madrid line is not a fair comparison: Madrid has no smoothing and no Amsterdam labels.
- **Next steps:**
  - ordinal (year-number) prediction
  - smarter smoothing that respects roads and rivers
  - more cities
