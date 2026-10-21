# Hack4Dev Handoff 2: Building Age Classification

Continuation of the first handoff (HANDOFF.md). Paste or upload both into the next chat. Where the two disagree, **this file wins** (see section 2).

**Who:** Clive Moono, BSc IT student (Mulungushi University, Zambia). Strong web dev (Django, Node, Postgres). **Weak in data science / ML / statistics.** Explain step by step, in plain language, and define every term.

**The competition is INDIVIDUAL.** The organisers' notebooks say "team" and "teams". Read that as "you". Clive works alone.

**How the teaching has worked well:** give 1 to 3 small steps, then ask for a screenshot of one specific thing (an output, the memory number, an error). Clive sends screenshots, not typed output. Don't tell him to run everything and report back; ask only for the outputs that matter.

---

## 1. Where the chat ended

- Clive is in JupyterLab at `https://dsrh2026-mu-4.idia.ac.za/user/participant-d5/lab`, working in his **own copy** `2-Reading_Data-Copy1.ipynb` (folder `Building_Age_Classification/`). The original `2-Reading_Data.ipynb` is untouched.
- He ran Notebook 2 cell by cell up to the **band-correlation heatmap cell**, which was still running (`[*]`) in the last screenshot. Below it is section 2.11 (Summary). The notebook is effectively finished.
- He then asked, "how much more data is needed before we start doing the real thing?" The answer given: **none**. All data is already in hand. What remains is finishing Notebook 2, then running Notebook 3 and Notebook 4 to reproduce the baseline, then building the test bench.
- **One open question was asked and not answered:** *when does the hackathon end?* It decides the schedule (the server shuts down at the end of the final day; keep the last ~25% of the time for freezing the code and building the slides).
- **Not done yet:** shutting down kernels, saving the copy after the heatmap finished (autosave said "Saving started"), Notebook 3, Notebook 4.
- **Kernels:** after he restarts or reopens, there may be stray kernels (Notebook 1's kernel, and the kernel the original `2-Reading_Data.ipynb` tab had). Have him check the Running panel (circle-with-square icon in the left sidebar) and shut down unused ones.
- Kernel memory is lost when a kernel is shut down. The notebook's text and saved outputs remain. To get back quickly: click the cell to continue from, then **Kernel → Restart Kernel and Run up to Selected Cell…**, and wait for `Idle` before pressing anything.

## 2. Corrections to the first handoff

| First handoff said | Actually |
|---|---|
| 3 deliverables | **4 deliverables.** The 4th is a **written justification, max 300 words** (model design, transfer strategy, interpretation of the F1 scores). |
| Notebooks use `DATA_DIR = "../data"`, check the path | On the server the notebooks sit **beside** `data/`, so change it to `DATA_DIR = "data"`. Done in the copy of Notebook 2. Must be repeated in Notebooks 3 and 4. |
| "Class 1 dominates" (notebook text) | **Class 2 is the largest in both cities** (see 4.2). |
| "Read the repo README" | There is **no README.md** in `Building_Age_Classification/`. Contents: `data/`, the four notebooks, and `METRIC_LEARNI…` (a Markdown file, not yet opened, probably background on metric learning). Package install commands may be in the Introduction notebook or in `shared/`; **not checked**. Don't guess paths. |
| Brief says "four Amsterdam F1 scores" | The brief itself is inconsistent: it lists five sample sizes (5, 25, 50, 100, 200) but says four scores in the slide requirements. Still unresolved; report all five. |

## 3. Competition facts (from Notebook 1)

- **Task:** classify each 30 m Landsat pixel (it contains buildings) into building-age class 1 to 4. Output is one integer per pixel.
- **Class boundaries:** Class 1 is before the city event year, Class 2 is event year to 1984, Class 3 is 1984 to 2004, Class 4 is 2004 to 2024. City event years (from the notebook code): **Madrid 1960, Amsterdam 1945.** Labels are not in the files; they are derived from `weighted_mean_year` with `pd.cut(bins=[-inf, event, 1984, 2004, inf], labels=[1,2,3,4])` (bins are right-inclusive, so exactly 1960 is Class 1).
- **Evaluation:** Madrid cross-validation (mean ± std macro F1 and confusion matrix). Amsterdam: transfer with **n = 5, 25, 50, 100, 200 labelled pixels per class**, mean ± std macro F1. The organisers also score both cities on **hidden held-out test sets**.
- **Deliverables:** (1) trained Madrid model, (2) runnable transfer code with `n` as a parameter and a fixed seed, (3) PowerPoint: abstract of at most 150 words on slide 1, design decisions and what worked or didn't, a table of Madrid F1 and Amsterdam F1s with error bars, a plot of F1 with error bars versus log2(n), (4) written justification of at most 300 words.
- **Four independent prizes:**
  1. Best **average** F1 across all Amsterdam models
  2. Best **peak** F1 (best single Amsterdam model)
  3. Best **low-data** F1: the **n=25** model only. Called the hardest, because it rewards representations that truly transfer across cities.
  4. Best **originality**, judged qualitatively on abstract and slides. It can go to a lower-F1 entry with a creative approach.
- **Baseline to beat** (Notebook 4: 60 temporal features + Random Forest + prototype transfer), from the first handoff: Madrid CV about 0.62 ± 0.01; Amsterdam zero-shot 0.34; n=5 0.54; n=25 0.60; n=50 0.61; n=100 0.61; n=200 0.615. **Not yet reproduced on the server.**
- **Data pipeline facts:** Landsat 5/7/8/9, summer scenes (June to August), up to 3 observations per pixel per year (`obs_1..3` with `qa_valid_N`), years 1984 to 2025, bands harmonised to the OLI scale (Roy et al. 2016). Only pixels with at least 15% building coverage are included. Pixels with zero or saturated values and construction years before 1850 were removed upstream.

## 4. Data findings from Notebook 2 (verified on the server)

**4.1 Sizes**

| | Rows (pixel-years) | Unique pixels |
|---|---|---|
| Madrid (`madrid_train.parquet`) | 3,172,765 × 48 cols; 3,137,920 after flat view and cleaning | 76,263 |
| Amsterdam (`amsterdam_data.parquet`) | 1,049,960 after cleaning | 25,992 |

Years 1984 to 2025 (42 distinct years). Data folder: `Building_Age_Classification/data/` holds both parquet files and a `preprocessed/` folder (contents not yet inspected; Notebook 3 writes `preprocessed/preprocessed_data.pkl` for Notebook 4).

**4.2 Class counts (unique pixels)**

| | Class 1 | Class 2 | Class 3 | Class 4 |
|---|---|---|---|---|
| Madrid | 13,794 | **27,152** | 18,672 | 16,645 |
| Amsterdam | 7,568 | **8,802** | 6,745 | **2,877** |

Madrid row counts per class: 576,190 / 1,125,456 / 780,886 / 690,233. Class 4 is 22% of Madrid but only 11% of Amsterdam. **The cities have different class proportions**, so a Madrid-trained model will over-predict Class 4 in Amsterdam unless corrected. Macro F1 weights all four classes equally, so rare classes matter.

**4.3 Cleaning rules found**

- Remove rows with **Blue > 15,000**. Reason: a 2003 Landsat 7 scene (`LE07_L2SP_199023_20030529`) has Blue up to 64,126 and the standard `qa_valid` flag misses it (cirrus bit isn't checked). Removed: 34,845 Madrid rows, 12,917 Amsterdam rows. The notebook says to apply the same threshold in Notebook 3.
- The flat view still has **Red/NIR/SWIR maximums of about 64,000 to 66,000**, and a quality check found **23 Madrid and 7 Amsterdam rows with a zero** in some band (Blue and Green minimums are 0). Plan: drop zero rows and cap or clip all bands, not just Blue.
- `df_flat` takes, per row, the first valid observation among `obs_1`, `obs_2`, `obs_3`.
- Madrid SWIR1 per-pixel year-on-year-change histogram has an x-axis out to 10,000, so some pixels have extreme jumps. Prefer robust features (medians, clipped differences).
- Band statistics (Madrid, flat view): mean Blue 10,532, Green 11,474, Red 12,619, NIR 15,324, SWIR1 16,036, SWIR2 14,649.

**4.4 What the plots showed** (observations; the "use" column is hypothesis to test, not proven)

| Observation | Possible use |
|---|---|
| Class order of mean reflectance is consistent in every year: Class 1 darkest, Class 4 brightest, but the gap is small (e.g. Madrid NIR gap about 1,500 to 2,000) and the ±1 std bands overlap heavily. | One feature won't be enough; combine bands and temporal statistics. Explains the baseline's ceiling. |
| **All classes move together year by year** (Madrid dips in 1997, 2001, 2007, 2009, 2014, 2022, 2025; spikes in 2000; Amsterdam anomalies in 1994 and 2000). These swings are as big as the class gaps. They come from the scene, not the buildings. | Subtract the **city-wide median per band per year** before building features. |
| **Cities differ by a roughly constant offset.** Madrid Class 1 NIR is about 15,000 versus Amsterdam about 12,500 to 13,500; SWIR1 about 15,000 to 18,000 versus 12,000 to 14,000. Amsterdam's per-pixel mean histograms sit left of Madrid's in all six bands. | Per-city standardisation (fit on each city's own unlabelled pixels). Key for the n=25 prize. |
| **Std of year-on-year change:** Amsterdam Blue/Green/Red cleanly splits Classes 1 and 2 (narrow) from Classes 3 and 4 (broad). In Madrid the split is weaker; in NIR it's nearly absent. | Variability features; but check they transfer. |
| Amsterdam Class 4 is brightest in NIR in the 1980s to 2000s, then merges with Classes 2 and 3 after about 2010 (consistent with bare or vegetated land before construction). | Early-period versus late-period features (e.g. mean 1984 to 1995 minus mean 2015 to 2025). |
| Some Class 3 pixels show high, unstable SWIR1 before the construction year and settle after it (Amsterdam pixels built about 1984 and 1993; Madrid pixel built 2004). Not all pixels do this (a Madrid Class 4 pixel stays high). | Change-point features: biggest jump and its year, variance before versus after. |
| Single-pixel time series are noisy (swings of 3,000 or more year to year) and the long-run trend slopes downward for most pixels. | Aggregate and use robust statistics. |
| **Construction-year histogram:** the classes are slices of a continuous scale; many pixels sit right next to a boundary (Madrid has big peaks just below 1960 and just above 2004). `weighted_mean_year` is an average over buildings, so labels near boundaries are inherently noisy. | Explains why F1 stalls near 0.62. Consider predicting the year as a number and cutting it, or an ordinal approach; weight training samples by `coverage` (a 0.8-coverage pixel's label is more trustworthy than a 0.15 one). |
| Madrid Class 4 per-pixel spread widens around 1998 to 2015 (pixels in various stages of construction). | Local variance features. |
| Blue, Green, Red are highly correlated; NIR/SWIR1/SWIR2 add independent information. | Don't rely on RGB; keep all six bands. |

## 5. Server and environment (carried over, still valid)

- 16 CPUs, 128 GB RAM (about 120 GB usable), 200 GB disk. **RAM is the bottleneck;** the monitor kills the largest notebook ("kernel died"). The server may be shared; organisers advise staying near a third of the RAM until coordinated.
- Monitor with `htop` in a Terminal (quit with `q`), the **Mem** reading in the bottom bar, and the **Running Terminals and Kernels** panel. Shut down unused kernels, especially orphans.
- Everything the provided notebooks need is already installed. Add packages for everyone with `pip install <pkg>` into the default venv in `shared/`, or for yourself with `pip install --user <pkg>`. Own venv recipe: `python -m venv <path>`, `source <path>/bin/activate`, `pip install ipykernel`, `python -m ipykernel install --user --name <name>`. **Exact commands are supposed to be in a README that wasn't found; ask the tutors or look in `shared/`.**
- Upload with the arrow button in the file browser. Download single files by right-click, Download. Folders can't be downloaded: `tar -czf results.tar.gz <folder>` first.
- **The server shuts down at the end of the final day. Download everything before then.**
- Support order: README, then tutors, then regional organisers (include a screenshot, username `participant-d5`, and the server URL).
- Memory observed on this server: 119 MB at the Launcher; about 187 MB with a Notebook 1 kernel; about 430 MB for a fresh kernel; **2.88 GB after loading Madrid; about 3.6 GB after loading Amsterdam and building the flat views; about 3.5 GB at the end.** That's under 3% of the server, so there's plenty of headroom.
- Clive's laptop: notebooks also in `~/Documents/hack4dev` (git repo linked to GitHub `Lilblucher`) with practice scripts `learn_notebook2.py` and `learn_notebook3.py` (fake data, local Anaconda).

## 6. JupyterLab lessons already taught (don't repeat from scratch)

- Interface tour: file browser, Launcher, tabs, Running panel, bottom status bar (kernel state, kernel count, Mem, mode).
- Cells: Markdown versus code; `Shift+Enter` runs and moves on (on the last cell it adds a new empty cell); `[*]` means still running; `[n]` is the run order; command mode (`Esc`) versus edit mode (`Enter`).
- Kernel menu: Interrupt, Restart, Restart and Run All, **Restart and Run up to Selected Cell**, Shut Down, Change Kernel.
- **Pitfalls he hit, to warn about again:**
  1. A duplicated notebook keeps the **old saved outputs** and has **no kernel**, so "Setup complete." showed without anything running. Look for `No Kernel` and the `[n]` numbers.
  2. In Select Kernel, choose **"Start python Kernel: Python 3"**, not "Connect to Existing" (that would share memory with another notebook).
  3. Running a later cell first in a fresh kernel gives `NameError: name 'plt' is not defined`. Run the cells above in order.
- Habit rules: work in own copies; save often (`Ctrl+S`, the dot on the tab means unsaved); shut down kernels when finished.

## 7. Updated plan

**Immediate**

1. Wait for the heatmap cell to finish, `Ctrl+S`, shut down the kernel. Clean up stray kernels in the Running panel.
2. Duplicate and run **Notebook 3** (preprocessing: set `DATA_DIR = "data"`, apply the Blue ≤ 15,000 rule plus the extra cleaning). Watch the memory and note what `preprocessed_data.pkl` holds.
3. Duplicate and run **Notebook 4**, then **reproduce the baseline numbers** in section 3. Record them.
4. Open `METRIC_LEARNI…`.md and look for the README or install commands.

**Then the real work**

5. **Build a test bench first:** one function for Madrid models (repeated CV plus **spatial-block CV**, because neighbouring pixels leak) and one for Amsterdam transfer at each n (about 20 random draws, fixed seed), logging every result to a CSV with the seed.
6. **Quick wins, in order:** per-city standardisation; per-year city-median subtraction; spatial-neighbourhood features (neighbours' features, never labels); construction-event features (largest jump and its year, early-versus-late period means, slope, local variance); LightGBM/XGBoost with class weights; label or ordinal tricks (predict the year then bin; weight by coverage).
7. **Better transfer** (the baseline prototype method doesn't actually use the Madrid model): Madrid model probabilities as features; Madrid data plus up-weighted Amsterdam samples; fine-tuning a boosted model on the Amsterdam samples; self-training with pseudo-labels; prior-shift correction for the different class proportions. A different method per n is allowed. **Prioritise n=25** (the low-data prize), then average F1.
8. Keep the last ~25% of the time to freeze the code, rerun with the fixed seed, write the 150-word abstract and the 300-word justification, and build the slides (F1 table with error bars and the F1 versus log2(n) plot).

## 8. Questions to ask the organisers

1. The brief says four Amsterdam F1 scores but lists five sample sizes. Which do they want?
2. Is the hidden test set spatially separate from the training pixels?
3. Are the 1960 (Madrid) and 1945 (Amsterdam) class boundaries final?
4. Is there a README with the package install commands, and where?
5. (Clive's own) When does the hackathon end, and when does the server shut down?
