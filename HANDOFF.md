# Hack4Dev Handoff — Building Age Classification

**Who:** Clive Moono, BSc IT student (Mulungushi University, Zambia). Strong web dev (Django, Node, Postgres), **weak background in data science / ML / statistics** — explain things step by step, plain language, no jargon without a definition.

**Goal of the next chat:** teach Clive how to use **JupyterLab** on the hackathon server, hands-on and step by step, so he can run and modify the provided notebooks. Then continue toward winning the competition.

**Important:** the competition is **INDIVIDUAL**. Anywhere the organisers' material says "team", read it as "one participant". Clive works alone — no task splitting.

---

## 1. The environment

- **URL:** `https://dsrh2026-mu-4.idia.ac.za/user/participant-d5/lab` (JupyterLab, already logged in; credentials already given).
- **File browser (left pane) shows:**
  - `Building_Age_Cla…/`: his own copy of the hackathon repo (notebooks, data folder, README).
  - `shared/`: shared folder. It also holds the default Python virtual environment.
- **Launcher offers:** Notebook (Python 3), Console, Terminal, Text File, Markdown File, Python File.
- **Status bar** at the bottom shows `Mem: …` for the notebook that's open. In his screenshot it was 119 MB.
- **Local copy:** the notebooks are also in `~/Documents/hack4dev` on his laptop, which is a git repo linked to GitHub (`Lilblucher`). That folder also holds his practice scripts `learn_notebook2.py` and `learn_notebook3.py`, which run on fake data with local Anaconda.

## 2. Server rules (from `Hack4Dev: Computing Resources for the Hackathons.txt`, a transcript of the IDIA sysadmin's video)

- **Server size:** 16 CPUs, 128 GB RAM (about 120 GB usable by Jupyter), 200 GB disk.
- **RAM is the main bottleneck.** If total use goes over the limit, a monitor **kills the largest open notebook** and a "kernel died" dialog appears.
  - The server may be shared with other participants. The organisers advise staying at about a third of the RAM until you've coordinated.
- **Monitoring:**
  - `File → New → Terminal`, then run `htop`. It shows per-CPU load and total server memory. Quit with `q`.
  - The status bar at the bottom of each notebook shows that notebook's memory.
  - The **Running Terminals and Kernels** panel (left sidebar, the circle/stop icon) lists every kernel. Shut down kernels you don't need, and especially "orphan" kernels that have no notebook attached.
- **Packages:** everything the provided notebooks need is already installed. Don't install anything to run them.
  - To add a package for everyone: `pip install <pkg>` into the default venv in the `shared` folder.
  - To add one for yourself only: `pip install --user <pkg>`.
  - **The exact commands are in the repo README on the server.** Have Clive open that README; don't guess the paths.
- **Your own virtual environment** (only needed when packages conflict), run in the terminal:
  1. `python -m venv <path>`
  2. `source <path>/bin/activate`
  3. `pip install ipykernel`
  4. `python -m ipykernel install --user --name <name>`

  A new kernel then shows up in the Launcher. These commands are also in the README.
- **Upload:** the upload arrow button in the file browser.
- **Download:** right-click a file → Download. Folders can't be downloaded, so bundle them first: `tar -czf results.tar.gz <folder>`, then download the `.tar.gz`.
- **The server shuts down at the end of the final day.** Download everything before then.
- **Support:** README first, then the tutors, then the regional organisers. For organisers, include the error screenshot, the username (`participant-d5`) and the server URL.

## 3. Suggested Jupyter teaching plan for the new chat

1. A tour of the interface: file browser, launcher, tabs, kernels panel, status bar.
2. Notebook basics:
   - cells: code vs. markdown
   - `Shift+Enter` to run a cell
   - execution order and the `[n]` counters
   - Kernel → Restart / Interrupt / Restart & Run All
   - why running cells out of order causes bugs
3. Open the terminal and run `htop`. Read the repo README and find the data path. Notebooks use `DATA_DIR = "../data"`; check where the parquet files actually are.
4. Run **Notebook 2 → 3 → 4** in order, watching memory. Write down the baseline numbers (see §4).
   - Notebook 3 saves `../data/preprocessed/preprocessed_data.pkl`, which Notebook 4 loads.
5. Good habits:
   - Save often.
   - Shut down kernels when finished.
   - Work in your own copies of the notebooks.
   - Move stable code into `.py` files.
   - Clear outputs before committing to git, because the notebooks are about 7 MB with their outputs.
   - Never commit `*.parquet` / `*.pkl` / `data/` (add a `.gitignore`), and keep the repo private unless the organisers allow the data to be public.
6. Getting files out: download single files, or bundle with tar. Or use git from the server terminal, if git and network access are available there (check).

## 4. The challenge (summary)

- **Task:** classify each 30 m Landsat pixel into building-age class 1–4 from its yearly spectral time series (Blue, Green, Red, NIR, SWIR1, SWIR2), 1984–2025.
  - Classes: Madrid <1960 / 1960–84 / 84–04 / 04–24. Amsterdam <1945 / 1945–84 / 84–04 / 04–24.
- **Data:** `madrid_train.parquet` (76k pixels, 3.2M pixel-year rows) and `amsterdam_data.parquet` (26k pixels).
  - Wide format: up to 3 observations per row (`obs_1..3`), with `qa_valid_N` flags.
  - Remove haze rows where Blue > 15,000.
- **Evaluation:**
  - Madrid: repeated cross-validation, reporting the mean ± std of **macro F1** and the confusion matrix.
  - Amsterdam: few-shot transfer from the Madrid model with **n = 5, 25, 50, 100, 200 labelled pixels per class**, reporting the mean ± std macro F1.
  - The organisers score both cities on hidden test sets.
- **Deliverables:**
  1. The Madrid-trained model.
  2. Runnable transfer code, with `n` as a parameter and a fixed seed.
  3. A PowerPoint with:
     - a ≤150-word abstract on slide 1
     - design decisions and what worked / didn't
     - an F1 table with error bars
     - a plot of F1 vs. log2(n)
- **Baseline to beat** (Notebook 4: 60 temporal features + Random Forest + prototype transfer):

  | Setting | Macro F1 |
  |---|---|
  | Madrid CV | ≈ 0.62 ± 0.01 |
  | Amsterdam zero-shot | 0.34 |
  | Amsterdam, n=5 | 0.54 |
  | Amsterdam, n=25 | 0.60 |
  | Amsterdam, n=50 | 0.61 |
  | Amsterdam, n=100 | 0.61 |
  | Amsterdam, n=200 | 0.615 |

## 5. Winning plan (agreed direction, not yet started)

1. Reproduce the baseline on the server.
2. Build a **test bench** first:
   - one function to score Madrid models (repeated CV, plus **spatial-block CV**, because neighbouring pixels leak)
   - one to score Amsterdam transfer at each n with about 20 random draws
   - log every result to a CSV
3. Quick wins to test, in order:
   - Per-city standardisation (fit the scaler on each city's own unlabelled pixels).
   - Subtract the city-wide median for each band in each year before aggregating. This removes sensor and atmosphere drift.
   - Spatial-neighbourhood features (3×3 / 7×7 averages of neighbours' *features*, never their labels).
   - Construction-event features: biggest-jump year and size, slope, per-decade means.
   - LightGBM/XGBoost with class weights.
4. Better transfer. The baseline prototype method doesn't actually use the Madrid model. Try:
   - Madrid model probabilities as extra features
   - Madrid + upweighted Amsterdam samples
   - fine-tuning a boosted model on the Amsterdam samples
   - self-training with pseudo-labels

   A different method per n is allowed.
5. Keep the final ~25% of the time to freeze the code, rerun it with the fixed seed, and build the slides.

**Questions to ask the organisers:**

- The brief says "four Amsterdam F1 scores" but lists five sample sizes. Which do they want?
- Is the hidden test set spatially separate?
- Are the 1960 / 1945 boundaries final?
