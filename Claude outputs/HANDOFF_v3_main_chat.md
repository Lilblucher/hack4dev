# HANDOFF v3: Hack4Dev Building Age Classification (main chat → new main chat)

Written Thu 22 Oct 2026, around 13:30 (Africa/Lusaka). Paste this into a new chat to continue.

---

## 0. How to work with me (Clive): read first

- I'm **Clive Moono**, a BSc IT student at Mulungushi University, Zambia. I'm strong in web dev but **weak in ML, statistics and data science**. Explain everything in **plain language**. For every command, say **what it does**.
- **I work alone.** Always "I/my", never "we/our/us", in slides, docs and everything else.
- **Never act without my approval.** State the plan first, ask, then do it. Never access my Jupyter server yourself. If you need something from there, ask me.
- **Script writing goes to Claude Code** on my laptop. The main chat writes **documents**: md handoffs, slides, abstract, justification, PDF.
- **My setup:**
  - **Main chat** (this one): documents, judging, strategy.
  - **Testing/server chat:** guides me on the JupyterLab server `dsrh2026-mu-4.idia.ac.za/user/participant-d5`, folder `Building_Age_Classification/`.
  - **Claude Code** (laptop): data analysis and script edits. Its brief is `CLAUDE.md` in the hack4dev folder.
  - I carry `.md` files between them.
- **Laptop folder:** `/home/clive/Documents/hack4dev/`.
  - Deliverables go in `Claude outputs/`.
  - The latest server download is in `hack4dev_final1/`.
  - Don't train on the parquets on the laptop. They're for analysis only.

## 1. Timeline

- **Modelling freeze:** Thu 22 Oct, about 14:00. The final is done; see §4.
- **Presentation:** Fri 23 Oct, morning.

## 2. The competition

- **Task:** Landsat 30 m pixel time series (1984–2025; Blue/Green/Red/NIR/SWIR1/SWIR2, up to 3 slots per year with `qa_valid`) → **4 building-age classes**.
  - Madrid: <1960 / 1960–84 / 84–04 / 04–24.
  - Amsterdam: <1945 / 1945–84 / 84–04 / 04–24.
- **Metric:** macro F1.
  - Madrid: 5-fold random CV and spatial-block CV (64-px blocks).
  - Amsterdam: few-shot transfer with n = 5/25/50/100/200 labelled per class, 20 draws, seed 42.
  - The hidden test sets are scored by the organisers.
- **Prizes:** best average (Amsterdam over n), best peak, low-data (n=25), originality.
- **Deliverables:**
  - the Madrid model
  - transfer code
  - a PPT with a ≤150-word abstract, a results table, and an F1 vs log2(n) plot
  - a ≤300-word written justification
- **Organisers' baseline:**
  - Madrid: 0.628 random CV, 0.579 spatial CV.
  - Amsterdam: 0.535 / 0.600 / 0.613 / 0.614 / 0.613; average 0.595.

## 3. My method (`bac.py` + scripts)

1. **Clean.** Take the first `qa_valid` slot each year; drop rows with Blue > 15,000 (haze).
2. **Features (v2).** Subtract each city's per-year median per band (removes scene effects), then compute:
   - robust stats, early/mid/late levels, trend
   - the size and year of the largest smoothed jump (change point)

   That's 112 features, plus 23 from the 5×5 neighbourhood = **135**. Scaling is per city.
3. **Madrid model.** Class-balanced **LightGBM** (N_JOBS=8).
4. **Amsterdam transfer, "blend".** The average of three advisers:
   - `proto`: Amsterdam prototypes
   - `recal`: the Madrid model's log-probabilities recalibrated with a logistic regression. This fixes the class mix (Class 4 is 22% of Madrid but 11% of Amsterdam).
   - `stack`: a regularised logistic regression on features + Madrid probabilities
5. **NEW: spatial smoothing.** 89.2% of neighbouring Amsterdam squares share a class (3.2× chance).
   - How it works: each square's probabilities are mixed 50/50 with the mean of its neighbours (3×3, 5×5 or 9×9 window), twice. Support squares stay fixed one-hot at their true class.
   - Function: `spatial_smooth`. Method suffixes: `_sm` (5×5), `_sm3`, `_sm9`.
   - It uses only predictions and the allowed labels.
6. **NEW: self-training.** `blend_st` adds confident pseudo-labels from the unlabelled squares and averages before/after. It helps only at small n.
7. **Final methods per n:**

   | n | method |
   |---|---|
   | 5, 25, 50 | `blend_st_sm` |
   | 100 | `blend_sm9` |
   | 200 | `blend_sm` |

**Scripts** (latest versions in `hack4dev_final1/` and on the server):

| Script | What it does |
|---|---|
| `bac.py` | The toolbox. |
| `run_experiment.py` | Experiments: `tr_new`, `tr_sm`, `cmp_*`, `w_boundary`, …; `--skip-cv`, `--smoke`. |
| `final.py` | The official run. Options: `--methods "5=..,25=.."`, `--reuse-cv`, `--run-dir`, `--smoke`. |
| `transfer.py` | Builds the Amsterdam model for one n. Options: `--n`, `--run-dir`, `--method`. |
| `predict.py` | Labels new squares. `--context` gives test squares their neighbours. |
| `accuracy_report.py` | Accuracy per model. |
| `check_data.py` | Data checks. |

**Server folders** (`runs/`):
- `lightgbm/`: the **fallback**, blend only.
- `lightgbm_improved/`: the **FINAL**.
- `development/`, `xgboost/`, `random_forest/`, `extra_trees/`, `sklearn_boosting/`, `logistic_regression/`, `comparison/` (includes `accuracy_table.csv`).

## 4. FINAL results (`runs/lightgbm_improved`, seed 42; verified against `final_table.csv`)

| Setting | Baseline | Blend only (fallback) | **Final** |
|---|---|---|---|
| Madrid random CV | 0.628 ± 0.004 | 0.698 ± 0.003 | **0.698 ± 0.003** |
| Madrid spatial CV | 0.579 ± 0.024 | 0.619 ± 0.026 | **0.619 ± 0.026** |
| Amsterdam zero-shot | | 0.496 | 0.496 |
| Amsterdam n=5 | 0.535 ± 0.049 | 0.535 ± 0.047 | **0.562 ± 0.042** |
| Amsterdam n=25 | 0.600 ± 0.017 | 0.638 ± 0.012 | **0.669 ± 0.009** |
| Amsterdam n=50 | 0.613 ± 0.008 | 0.661 ± 0.008 | **0.693 ± 0.006** |
| Amsterdam n=100 | 0.614 ± 0.008 | 0.672 ± 0.007 | **0.707 ± 0.006** |
| Amsterdam n=200 | 0.613 ± 0.004 | 0.686 ± 0.005 | **0.719 ± 0.005** |
| Amsterdam average | 0.595 | 0.638 | **0.670** (0.6697) |

**`tr_sm` experiment** (Amsterdam F1 at n = 5 / 25 / 50 / 100 / 200, then average):

| Method | n=5 | n=25 | n=50 | n=100 | n=200 | Average |
|---|---|---|---|---|---|---|
| blend | 0.535 | 0.638 | 0.661 | 0.672 | 0.686 | 0.638 |
| blend_sm3 | 0.545 | 0.658 | 0.683 | 0.699 | 0.713 | 0.660 |
| blend_sm | 0.548 | 0.664 | 0.689 | 0.706 | 0.719 | 0.665 |
| blend_sm9 | 0.548 | 0.666 | 0.690 | 0.707 | 0.716 | 0.665 |
| blend_st_sm | 0.562 | 0.669 | 0.693 | 0.706 | 0.714 | 0.669 |

**Model comparison** (blend, before smoothing):

| Model | Madrid accuracy | Madrid F1 | Amsterdam avg accuracy | Amsterdam avg F1 |
|---|---|---|---|---|
| LightGBM | 0.701 | 0.698 | 0.645 | 0.638 |
| XGBoost | 0.692 | 0.690 | 0.647 | 0.640 |
| Random Forest | 0.679 | 0.674 | 0.640 | 0.630 |

The model choice barely matters for Amsterdam. Other things that didn't help: per-city scaling alone, building coverage, and self-training at n=200.

**Honest caveats (keep them in everything):**
1. The method per n was chosen as the best of five on the same 20 draws, so the figures are slightly optimistic. Say "about +0.03"; the gain is about 3× the draw std.
2. Smoothing needs neighbours. If the hidden test squares are scattered, the gain is smaller. `predict.py --context` supplies the Amsterdam squares around each test square.
3. n=200 Amsterdam (0.719) sits above the Madrid line (0.698), but that isn't a fair comparison. Don't say "Amsterdam beats Madrid".
4. Random CV inflates Madrid through neighbour leakage. Spatial CV (0.619) is the honest number.
5. n=5 is noisy (±0.04).
6. `tr_new` (self-training alone, `blend_st`) was not run. It's optional, before the freeze.

## 5. Deliverables made (all in `Claude outputs/` unless noted)

- **Slides deck artifact:** "Building Age from Space – Hack4Dev 2026", https://claude.ai/artifact/M39GsxVL6nCGweb6xiWXcH (version 9, 17 slides).
  - Slide order: cover (with the 150-word plain abstract), question, challenge, score, findings, pipeline, idea1–idea4, **idea5 (neighbours, 89%)**, results, plot (new chart with 3 lines + zero-shot), worked, **models (accuracy table)**, limits (4 cards incl. selection caveat), close.
  - It has speaker notes on every slide, including Q&A ("is it cheating?", "why is n=5 weak?", "would it work in Lusaka?").
  - The chart asset is `/_blob/4e3a78b96cc8e80b24e03e91daaa047e`.
  - It downloads as .pptx/PDF from the artifact.
- `DRAFT_abstract_justification_slides_v2.md`: the abstract (147 words) and justification (282 words) with final numbers, plus the results table, the "what each step added" table, the model table and talking points. Also saved in the project as `claude/FINAL_results_and_drafts_v2.md`.
- `How_My_Code_Works_v2.pdf`: a 9-page plain-language guide, including section 5b on smoothing, the final results and the model accuracy table.
- **Server-chat handoffs:**
  - `REPLY_server_to_main_spatial_smoothing.md`
  - `REPLY_main_chat_to_server_chat_4_freeze.md` (final steps: transfer.py n=25, optional tr_new, `tar -czf hack4dev_final_improved.tar.gz runs *.py experiments.ipynb`, freeze)
- **Claude Code briefs:**
  - `CLAUDE_CODE_BRIEF.md` (saved as `CLAUDE.md`)
  - `CLAUDE_CODE_TASK_spatial_smoothing.md`
- **Older (superseded):** `DRAFT_abstract_justification_slides.md`, `How_My_Code_Works.pdf`, and earlier SYNC/REPLY files.

## 6. Judge's assessment (honest, technical work only)

- **Score: 7.5/10** (it was 6/10 before smoothing).
- **Strengths:**
  - a large Amsterdam gain (+0.075 average, +0.069 at n=25 over the baseline)
  - better than the baseline at every n
  - an idea driven by the data (89% neighbour agreement)
  - clear evidence of what each step adds
  - unusually honest caveats
- **Weaknesses:**
  - Madrid is unchanged (spatial 0.619 is only +0.04)
  - smoothing / label propagation is a known technique
  - risk if the hidden test squares are scattered
  - n=5 is still weak
  - no ordinal model and no third city
- **Best prize chances:** low-data (n=25) and average. Then originality, if the 89% story is told well.
- **The path to 8+ is the presentation:**
  - explain smoothing in under a minute
  - answer "is it cheating?" calmly
  - show the grey-vs-orange gap on the chart
  - explain random vs spatial CV

## 7. Open / next tasks

1. **Waiting from the testing chat:**
   - the `transfer.py --n 25 --run-dir runs/lightgbm_improved` F1 line
   - the optional `tr_new` table
   - confirmation that `hack4dev_final_improved.tar.gz` downloaded

   If `tr_new` arrives, add the "self-training alone" row to the deck's worked slide and the drafts.
2. **Ask the organisers:** do the hidden Amsterdam test squares come with their neighbours?
3. **Presentation prep for Friday:**
   - a rehearsal script / timing
   - a Q&A drill
   - possibly export the deck to .pptx (from the artifact menu) as a backup
   - check that the deck renders well
4. **Make sure the submission contains:**
   - `runs/lightgbm_improved/models/stage1.joblib` + `amsterdam_n25_seed42.joblib`
   - the scripts
   - `final_table.csv`, `f1_vs_log2n.png`
   - the abstract and justification

   Keep `runs/lightgbm/` and `hack4dev_final.tar.gz` as the fallback.
5. **Known cosmetic issue:** the server's own `f1_vs_log2n.png` legend says "Our transfer". Use the deck's chart, or ask Claude Code to change the label to "My transfer" (only after the freeze if it means regenerating; it doesn't change any numbers).
