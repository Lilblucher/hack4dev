# Hack4Dev: Building Age Classification (Clive Moono)
## Drafts: abstract, written justification, slide outline

**Status of the numbers:** FINAL. Confirmed by the final run on the server (`final.py`, seed 42; Thu 22 Oct, 03:41): Madrid 0.6979 ± 0.0029 (random CV), 0.6188 ± 0.0265 (spatial CV); Amsterdam 0.5350 / 0.6376 / 0.6609 / 0.6723 / 0.6857 for n = 5 / 25 / 50 / 100 / 200; average 0.6383; zero-shot 0.4958. These match the experiment run exactly.

---

## 1. Abstract (max 150 words; this draft: 145)

I classify the construction age of buildings (four classes) from 40 years of Landsat time series, training on Madrid and adapting to Amsterdam with few labels. My model corrects for year-to-year changes affecting the whole scene by subtracting each city's yearly median reflectance. It then describes every pixel's history with robust statistics, early-versus-late changes, the timing and size of its largest reflectance jump, and the average signal of its neighbourhood. A class-balanced LightGBM model reaches a Madrid macro F1 of 0.698 (0.619 with spatially separated folds), against 0.628 for the baseline. To transfer to Amsterdam I blend three views: prototypes built from the Amsterdam examples, the Madrid model's probabilities recalibrated to Amsterdam's class mix, and a regularised classifier on both. With 25 labelled pixels per class Amsterdam F1 rises from 0.600 to 0.638; averaged over 5–200 labels, from 0.595 to 0.638.

---

## 2. Written justification (max 300 words; this draft: 298)

**Model design.** Landsat reflectance changes every year for reasons unrelated to buildings: sensor changes, haze, season. Plots showed these swings were as large as the differences between age classes. I therefore subtract, for every city, year and band, the city-wide median, so each pixel is described relative to its own city in that year. Each pixel's 42-year series (6 bands plus 5 indices) becomes 112 robust features: medians, spreads, early/mid/late levels, trend, typical yearly change, and the size and year of the largest smoothed jump (a construction signal). Neighbourhood averages (5×5 pixels) add 23 more. A class-balanced LightGBM model replaces the Random Forest.

**Transfer strategy.** The organisers' prototype method ignores the Madrid model. My "blend" averages three predictions:
1. Amsterdam prototypes.
2. The Madrid model's probabilities recalibrated with a small logistic regression on the Amsterdam examples, which corrects the different class mix (Class 4 is 22% of Madrid but 11% of Amsterdam).
3. A strongly regularised logistic regression on features plus Madrid probabilities.

Blend was best at every n.

**Interpreting the F1 scores.** Amsterdam F1 rises with more labels: 0.535, 0.638, 0.661, 0.672, 0.686 for n = 5, 25, 50, 100, 200, against the baseline's 0.535–0.614. Gains grow with n because more examples let the recalibration and stacking steps learn Amsterdam-specific patterns. At n = 5 my method matches the baseline but does not beat it; four examples per parameter are too few. Errors are almost all between neighbouring classes, which is consistent with label noise: a pixel's label is the average construction year of several buildings, and many pixels sit near a class boundary.

**Honest caveats.** Random cross-validation overstates Madrid accuracy because neighbouring pixels leak into each other's folds; spatial-block validation gives 0.619. Per-city scaling and building coverage gave no gain.

---

## 3. Slide outline (about 10 slides)

1. **Title + abstract.** Title, name, the 150-word abstract (required on slide 1).
2. **The problem.**
   - Pixel → age class 1–4.
   - Madrid has plenty of labels; Amsterdam has few.
   - Why transfer matters: any city in the world, with minimal labelling.
   - One sentence on the four prizes.
3. **What the data showed me** (3 findings, one small plot each, taken from Notebook 2):
   1. All classes move up and down together year by year, because of scene effects.
   2. Amsterdam is darker than Madrid in every band.
   3. Classes overlap heavily, and labels sit close to the class boundaries.
4. **Pipeline diagram.** Parquet → clean (Blue > 15,000 rule) → yearly city-median correction → 112 temporal features + 23 neighbourhood features → LightGBM (Madrid) → blend transfer (Amsterdam).
5. **Key design decisions.** Year normalisation; robust statistics; change-point features; neighbourhood context; LightGBM with class weights; blend transfer. One line each on *why*.
6. **Results table (required).**

   | Setting | Baseline | Ours |
   |---|---|---|
   | Madrid random CV | 0.628 ± 0.004 | 0.698 ± 0.003 |
   | Madrid spatial CV | 0.579 ± 0.024 | 0.619 ± 0.027 |
   | Amsterdam n=5 | 0.535 ± 0.049 | 0.535 ± 0.047 |
   | Amsterdam n=25 | 0.600 ± 0.017 | 0.638 ± 0.012 |
   | Amsterdam n=50 | 0.613 ± 0.008 | 0.661 ± 0.008 |
   | Amsterdam n=100 | 0.614 ± 0.008 | 0.672 ± 0.007 |
   | Amsterdam n=200 | 0.613 ± 0.004 | 0.686 ± 0.005 |
   | Average over n | 0.595 | 0.638 |

   ± = standard deviation over 20 random draws of the labelled pixels (Amsterdam) or over the cross-validation folds (Madrid).
7. **Plot (required).** `results/f1_vs_log2n.png`, F1 ± std vs log2(n). Ideally with the baseline as a second line (ask the main chat to add it).
8. **What worked / what didn't.**
   - Worked:
     - year normalisation + new features: +0.035 Madrid, +0.02 to 0.06 Amsterdam
     - neighbourhood features: about +0.015 Amsterdam
     - blend transfer, which beat prototypes by about 0.09 on average
   - Didn't work:
     - per-city scaling (no gain)
     - building coverage as a feature (no gain)
     - improving n=5
9. **Honest limitations.**
   - Random vs spatial CV: neighbour leakage inflates random CV.
   - Labels near the class boundaries are noisy, so most errors are between adjacent classes.
   - The neighbour features need the surrounding pixels; `predict.py` supplies them as context.
10. **Originality, and what's next.**
    - The idea: let the Madrid model's own opinion be recalibrated per city, which fixes the class-mix difference instead of starting from scratch.
    - Next:
      - predict the construction year as a number, then bin it (ordinal)
      - self-training on unlabelled Amsterdam pixels
      - test on more cities

**Speaker tip:** for every number, say what it means. For example: "0.638 at n = 25 means that with only 100 labelled pixels in Amsterdam I classify better than the organisers' baseline did with 800."
