# Hack4Dev Handoff v2 — Building Age Classification

**Who:** Clive Moono, BSc IT student (Mulungushi University, Zambia). Strong web dev (Django, Node, Postgres), **weak background in data science / ML / statistics**. Explain step by step, plain language, define any jargon.

**The competition is INDIVIDUAL.** Wherever the organisers' material says "team", read it as "one participant". No task splitting.

**Goal of the next chat:** continue the hands-on walkthrough (Notebook 3, then Notebook 4 to reproduce the baseline), then build the test bench and start the winning experiments.

**How the teaching has been working:** Clive runs cells one at a time with `Shift+Enter` and sends screenshots of key outputs only. He got confused when told to "run everything and show the output", so make it clear which outputs are needed (usually just one cell's output plus the memory reading). Plots are for him to look at unless asked.

---

## 1. Where we are

- **Done:** JupyterLab tour, kernels, memory; Notebook 1 read; Notebook 2 run end to end in his own copy `2-Reading_Data-Copy1.ipynb`. The last cell (band-correlation heatmap) was still running (`[*]`) at hand-off, so check it finished, then save.
- **Not yet seen:** Notebooks 3 and 4, the `METRIC_LEARNING…` markdown file, and the `shared/` folder contents.
- **Deadline:** unknown. Clive was asked when the hackathon ends and has not answered. Ask again; it sets the plan (keep the last ~25% for freezing code and slides).
- **Memory use so far:** about 0.4 GB with a kernel open and nothing loaded, 2.9 GB after loading Madrid, about 3.5 GB with both cities and all plots. Far below the server limits.

## 2. The environment (verified)

- **URL:** `https://dsrh2026-mu-4.idia.ac.za/user/participant-d5/lab` (already logged in).
- **Repo folder `Building_Age_Classification/` contains:** `data/`, `1-Introduction.ipynb`, `2-Reading_Data.ipynb`, `3-Preprocessing.ipynb`, `4-Modelling.ipynb`, `METRIC_LEARNI….md` (unread).
- **`data/` contains:** `amsterdam_data.parquet`, `madrid_train.parquet`, and a `preprocessed/` folder (not yet opened; check whether it already holds `preprocessed_data.pkl` before running Notebook 3, so nothing is overwritten by accident).
- **There is no `README.md` in the repo folder.** The original hand-off said the pip / venv commands are in the README on the server. They may be in `shared/`, in the `METRIC_LEARNING` file, or in Notebook 1/3/4. Check before guessing any commands.
- **Local copy:** notebooks also in `~/Documents/hack4dev` on his laptop (git repo linked to GitHub `Lilblucher`), with practice scripts `learn_notebook2.py` and `learn_notebook3.py` (fake data, local Anaconda).

### Path fix (important)
The notebooks say `DATA_DIR = "../data"`, which is correct only when notebooks sit in a `notebooks/` subfolder. On this server the notebooks sit **beside** `data/`, so use `DATA_DIR = "data"`. Done in the Notebook 2 copy. **Repeat in Notebooks 3 and 4.**

### Gotchas Clive hit
- A duplicated notebook (right-click → Duplicate) has **no kernel** and keeps the **old saved outputs**, so "Setup complete." looked like it had run. Real runs show `[n]` numbers and the kernel indicator reads `Python 3 | Idle`.
- In the **Select Kernel** box, choose **Python 3 under "Start python Kernel"**. Never "Connect to Existing python Kernel" (that shares the original notebook's memory).
- Running a plot cell first after a restart gave `NameError: name 'plt' is not defined`. Cells must run in order. Safe recovery: click the target cell, then **Kernel → Restart Kernel and Run up to Selected Cell…**, and wait for `Idle` before pressing anything.
- Two kernels were running (Notebook 1's was left open). Shut down unused ones in the Running panel (circle-with-square icon).
- Work in copies (`…-Copy1.ipynb` or `…_mine.ipynb`). Press `Ctrl+S` often; a dot on the tab means unsaved.

## 3. Server rules (from the organisers' transcript)

- **Size:** 16 CPUs, 128 GB RAM (about 120 GB usable), 200 GB disk. **RAM is the bottleneck:** if total use is too high, the largest open notebook is killed ("kernel died"). The server may be shared; the organisers advise staying at about a third of the RAM until coordinated.
- **Monitor:** `File → New → Terminal`, then `htop` (quit with `q`); the status bar shows each notebook's memory; the **Running Terminals and Kernels** panel lists all kernels (shut down orphans).
- **Packages:** everything the provided notebooks need is installed. Shared install: `pip install <pkg>` into the default venv in `shared/`. Personal: `pip install --user <pkg>`. (Exact commands: see "no README" note above.)
- **Own venv** (only if packages conflict): `python -m venv <path>`, `source <path>/bin/activate`, `pip install ipykernel`, `python -m ipykernel install --user --name <name>`. A new kernel then shows in the Launcher.
- **Upload:** upload arrow in the file browser. **Download:** right-click → Download; folders can't be downloaded, so `tar -czf results.tar.gz <folder>` first.
- **The server shuts down at the end of the final day. Download everything before then.**
- **Support:** README / tutors first, then regional organisers (include screenshot, username `participant-d5`, server URL).

## 4. The challenge (from Notebook 1)

- **Task:** classify each 30 m Landsat pixel (that contains buildings) into building-age class 1–4 from its spectral time series (Blue, Green, Red, NIR, SWIR1, SWIR2), 1984–2025.
- **Classes:** 1 = before the city event; 2 = event to 1984; 3 = 1984–2004; 4 = 2004–2024. Madrid event = **1960**, Amsterdam = **1945** (these are the values used in the notebook's `CLASS_EVENTS`).
- **Labels are not in the files.** Derive them from `weighted_mean_year` with `pd.cut` using bins `[-inf, event, 1984, 2004, inf]` (right-inclusive, so exactly 1960 is Class 1).
- **Evaluation:**
  1. Train a transferable model on Madrid.
  2. Cross-validate on Madrid: mean ± std **macro F1** and confusion-matrix proportions.
  3. Build a transfer procedure that uses a few labelled Amsterdam pixels.
  4. Cross-validate on Amsterdam for **n = 5, 25, 50, 100, 200 labelled pixels per class**; report mean ± std macro F1.
  5. Organisers score both cities on **hidden held-out test sets**.
- **Four deliverables (the original hand-off listed only three):**
  1. Trained Madrid model.
  2. Runnable transfer code, parameterised by `n`, with a fixed random seed.
  3. PowerPoint: abstract (≤150 words) on slide 1; key decisions (what worked / didn't); table of Madrid F1 plus the Amsterdam F1s with error bars; plot of F1 vs log2(n).
  4. **Written justification, max 300 words:** model design, transfer strategy, interpretation of the F1 scores.
- **Four independent prizes:**
  - **Best average F1:** mean across all five Amsterdam models.
  - **Best peak F1:** best single Amsterdam model.
  - **Best low-data F1:** the **n = 25** model only. The organisers call this the hardest; it rewards features that truly transfer across cities.
  - **Best originality:** judged on the abstract and slides; can go to a lower-F1 but creative approach.
- **Baseline to beat (Notebook 4: 60 temporal features + Random Forest + prototype transfer):**

  | Setting | Macro F1 |
  |---|---|
  | Madrid CV | ≈ 0.62 ± 0.01 |
  | Amsterdam zero-shot | 0.34 |
  | Amsterdam n=5 | 0.54 |
  | Amsterdam n=25 | 0.60 |
  | Amsterdam n=50 | 0.61 |
  | Amsterdam n=100 | 0.61 |
  | Amsterdam n=200 | 0.615 |

## 5. Data facts found by running Notebook 2

**Format and cleaning**
- Wide format: each row = one 30 m pixel in one year, up to 3 observations per row (`obs_1..3`) with `qa_valid_N` flags. Bands are harmonised to the OLI scale (Roy et al. 2016). Pre-filtered to pixels with building coverage ≥ 0.15 (mean 0.50, median 0.46, max 1.00).
- `df_flat` takes the first valid observation per row. Then **rows with Blue > 15,000 are removed** (haze; e.g. scene `LE07…20030529` has Blue up to 64,126 and slips through the QA flag). Apply the same threshold in Notebook 3.

| | Raw rows | After flat view | Pixels (locations) | Blue>15,000 removed |
|---|---|---|---|---|
| Madrid | 3,172,765 (48 columns, 42 years) | 3,137,920 (98.9%) | 76,263 | 34,845 |
| Amsterdam | not recorded | 1,049,960 | 25,992 | 12,917 |

- **Remaining dirt:** the corrupt-row check flags **23 Madrid and 7 Amsterdam rows** (a band equal to 0; Blue/Green min is 0). Red, NIR, SWIR1 and SWIR2 still reach 64,000–66,000 because only Blue was capped. **Cleaning rule for Notebook 3:** drop rows with a zero in any band, and cap the other bands too.
- Madrid band means (flat view): Blue 10,532, Green 11,474, Red 12,619, NIR 15,324, SWIR1 16,036, SWIR2 14,649.

**Class balance (unique pixels).** Note: the notebook text says "Class 1 dominates", but **Class 2 is the largest in both cities**.

| | Class 1 | Class 2 | Class 3 | Class 4 |
|---|---|---|---|---|
| Madrid | 13,794 | 27,152 | 18,672 | 16,645 |
| Amsterdam | 7,568 | 8,802 | 6,745 | 2,877 |

Madrid row counts: 576,190 / 1,125,456 / 780,886 / 690,233. **Prior shift:** Class 4 is 22% of Madrid but only 11% of Amsterdam, so a Madrid-trained model will over-predict Class 4 in Amsterdam. Every Amsterdam class has ≥ 2,877 pixels, so balanced draws up to n = 200 per class are always possible.

## 6. What the plots showed (and why it matters)

1. **Labels are noisy near class boundaries.** `weighted_mean_year` is an average over buildings, so many pixels sit on a boundary. Madrid has big peaks just below 1960, 1965–75, and 2005–2010 (just after the 2004 boundary). Amsterdam's old buildings peak around 1925–35 (well before 1945), so its Class 1/2 split is cleaner. Expect most errors between adjacent classes; this helps explain the ~0.62 ceiling.
2. **Class means are ordered but close.** In Madrid every band has Class 1 darkest and Class 4 brightest, but the NIR gap is only ~1,500–2,000 and the ±1 std bands overlap heavily. No single feature separates the classes.
3. **Whole years go wrong for all classes at once.** Class-mean curves dip and peak together (dips 1997, 2001, 2007, 2009, 2014, 2022, 2025; peaks 2002, 2008, 2016, 2023). Swings of ~1,000–1,500 are as large as the class gaps. Single-pixel plots show year-wide spikes (Madrid 2000 in NIR ≈ 23,500 and SWIR1 ≈ 28,700; Amsterdam 1994 and 2000; a Madrid drop in 2025). In some years (1997, 2000–01) the class gaps nearly vanish. These are scene effects, not building effects.
4. **The two cities differ by a roughly constant offset.** Class 1 NIR ≈ 15,000 in Madrid vs ≈ 12,500–13,500 in Amsterdam; SWIR1 ≈ 15–18k vs ≈ 12–14k; Class 4 NIR also ≈ 2,000 lower in Amsterdam. In the per-pixel mean histograms every Amsterdam band sits to the left of Madrid's.
5. **Construction signal exists but is not universal.** Some Class 3/4 pixels show unstable, bright SWIR1 before the build year, then settle (Amsterdam Class 3 pixel built ~1993: SWIR1 swings 16–24k then ≈ 12k after 1999; Madrid Class 3 pixel built 2004: SWIR1 ≈ 26k near 2001). Amsterdam's Class 4 NIR is brightest before ~2010, then merges with Classes 2–3. Class 4 also has much wider spread across pixels around 2000–2015.
6. **Year-on-year variability** separates Classes 1–2 (narrow) from 3–4 (broad), cleanly in Amsterdam Blue/Green/Red, weakly in Madrid, hardly in NIR. Madrid's SWIR1 std histogram has a tail out to ~10,000, so outliers remain; prefer robust statistics (median, MAD) over mean/std.
7. **Single-pixel time series are very noisy** (year-to-year swings of 3,000+ in Classes 1–2), with a general downward drift in reflectance over the period.
8. **Band correlation:** per the notebook text, Blue/Green/Red are highly correlated (redundant), while NIR, SWIR1 and SWIR2 add independent information. (The heatmap itself was still rendering at hand-off.)

## 7. Winning plan (updated)

1. **Reproduce the baseline** (Notebooks 3 → 4) and write down the numbers.
2. **Build a test bench first:**
   - One function to score Madrid models (repeated CV **plus spatial-block CV**, because neighbouring pixels leak).
   - One to score Amsterdam transfer at each n with ~20 random balanced draws (fixed seed).
   - Log every result to a CSV.
3. **Quick wins to test, in this order (now backed by evidence):**
   - **Subtract the city-wide median of each band for each year** before building features (removes the scene effects in §6.3).
   - **Per-city standardisation** (fit on each city's own unlabelled pixels; handles the offset in §6.4).
   - **Robust per-pixel statistics** (median, MAD, percentiles) instead of mean/std.
   - **Early-vs-late features:** e.g. mean over 1984–95 minus mean over 2015–25, per-decade means, biggest-jump year and size, slope, local variance around candidate build years.
   - **Spatial neighbourhood features** (3×3 / 7×7 averages of neighbours' *features*, never labels).
   - **Class weights** (macro F1 counts all four classes equally); consider weighting training samples by `coverage`.
   - **LightGBM / XGBoost.**
   - **Ordinal view:** predict `weighted_mean_year` as a number, then cut at the boundaries (errors become small; possible originality angle).
   - **Prior-shift correction** for Amsterdam (rebalance predicted probabilities toward Amsterdam's class mix).
4. **Better transfer** (the baseline prototype method does not really use the Madrid model): Madrid-model probabilities as extra features; Madrid + upweighted Amsterdam samples; fine-tune a boosted model on the Amsterdam samples; self-training with pseudo-labels. A different method per n is allowed. Prioritise **n = 25** (low-data prize), then average across all n.
5. **Keep the last ~25% of the time** to freeze code, rerun with the fixed seed, write the 300-word justification, and build the slides.

## 8. Immediate next steps

1. Check the Notebook 2 heatmap cell finished; `Ctrl+S`; shut down its kernel (and Notebook 1's).
2. Duplicate `3-Preprocessing.ipynb`; set `DATA_DIR = "data"`; pick the kernel correctly; run cell by cell. Add the cleaning rules from §5. It saves `data/preprocessed/preprocessed_data.pkl`, which Notebook 4 loads. Watch memory.
3. Duplicate and run `4-Modelling.ipynb`; compare with the baseline table in §4.
4. Build the test bench (§7.2), then run the experiments in order, logging every result.
5. Good habits: clear outputs before committing to git (notebooks are ~7 MB with outputs); never commit `*.parquet`, `*.pkl` or `data/` (add a `.gitignore`); keep the repo private unless the organisers allow the data to be public; move stable code into `.py` files; download everything before the server shuts down.

## 9. Questions for the organisers

- The brief says "four Amsterdam F1 scores" but lists five sample sizes (5, 25, 50, 100, 200). Which do they want? (Reporting all five is the safe default.)
- Is the hidden test set spatially separate from the training pixels?
- Are the 1960 / 1945 boundaries final?
- Where are the pip / venv install commands, given there is no README in the repo folder?
