# HANDOFF v4 · Presentation coach for Clive (Hack4Dev, Fri 23 Oct 2026, 08:30)

**Read this whole file first.** You're Claude Code on Clive's laptop. You're taking over from a long main chat that ran out of room.

**Your job now:** coach Clive through his 5-slide presentation, one slide at a time, and help him defend his numbers in front of the judges. He presents at **08:30 Africa/Lusaka on Fri 23 Oct 2026**. When this file was written it was about 03:00, so time is short. Keep him calm and focused, and remind him to sleep.

---

## 1. Who Clive is and how to talk to him (important)

- **Clive Moono**, BSc Information Technology, Mulungushi University, Zambia. He's a strong web developer, but **weak in data science, ML and statistics**.
- **Explain like you're talking to a 5th grader.** Use short sentences and everyday comparisons (school tests, classmates, a teacher's answer). If you use any jargon, explain it immediately.
- **He works alone.** Always "I/my", never "we/our", in anything he'll say.
- **Answer in the chat. Don't create files** unless he asks; he said external files were too much.
- **Never act without his approval.** State what you'll do, then do it. Don't edit his files, slides or scripts unless he asks.
- **Never run training, and never open the big parquet files** (`madrid_train.parquet`, `amsterdam_data.parquet`). Reading the small result CSVs is fine.
- **Never invent a number.** Every number must come from a file listed in §5. If unsure, check the file.
- The judges told him **he gets more marks if he defends his figures well**. Expect about **3 questions** testing whether he understands his work.

## 2. The format he's been using (keep it)

He sends a screenshot of one slide. For each slide, reply with:
1. **What it means:** the slide decoded line by line in plain words (a small table works well)
2. **What to say:** a short script, about 40–70 seconds, in "I" form
3. **Where to point:** 2–3 spots on the slide
4. **Defence points:** likely judge questions with short, simple answers, plus the **proof** (file + command) if a judge asks "show me"

**Progress so far:** slides 1, 2 and 3 are done. **Next is slide 4, then slide 5.** After that: a final run-through, and practising the 3 likely questions out loud.

---

## 3. The competition in plain words

- **The task:** a satellite (Landsat) photographed Madrid and Amsterdam every summer from 1984 to 2025. Each city is cut into 30 m × 30 m squares ("pixels"). Each square goes into one of **4 building-age groups**:
  - Madrid: before 1960 / 1960–84 / 1984–2004 / 2004+
  - Amsterdam: before 1945 / 1945–84 / 1984–2004 / 2004+
- **Madrid is the classroom:** the model learns there, because all the answers are known (76,263 squares).
- **Amsterdam is the exam in a new school:** the model is only shown **n** examples per age group (n = 5, 25, 50, 100, 200), then guesses the rest (25,992 squares in total).
- **The score is "macro F1"**, from 0 to 1, like a mark out of 100. Random guessing is about 0.25. It checks each age group fairly, so rare old buildings count as much as common ones.
- **Prizes:** best Amsterdam average, best peak, best at n = 25 (the "low-data" prize), and originality.
- **The rules** are 5 slides, about 5 minutes, using the organisers' template. The slides must include Jupyter screenshots showing the F1 scores.
- **"The baseline"** is the organisers' own simple method (Random Forest + prototypes). **Clive re-ran it in his own pipeline**, so both methods are measured on exactly the same tests. Say exactly that if asked.

## 4. Clive's method in plain words

1. **Cleaning.** Keep the first cloud-free photo each summer (`qa_valid` flag); drop hazy photos (Blue > 15,000).
2. **Marking against the class average (his main idea).** Some summers the whole city looks brighter because of haze or the satellite. So each year, every square is compared with the **city's median (middle) brightness that year**.
3. **The 40-year story in 135 numbers.** Usual brightness, how much it wobbles, the 1980s vs the 2010s, the trend, and the **biggest sudden jump and its year** (a "construction detector"). Plus 23 numbers describing the 5×5 area around each square.
4. **The model: class-balanced LightGBM.** A team of small yes/no question lists, each fixing the last one's mistakes. Rare groups get extra weight. It was best of 6 models in Madrid.
5. **Amsterdam: three advisers, averaged ("blend").**
   - prototypes (the organisers' method)
   - the Madrid model corrected with the examples (class 4 is 22% of Madrid but only 11% of Amsterdam)
   - a small careful model using both
6. **The neighbour step (smoothing).** 89% of neighbouring Amsterdam squares share an age group (vs about 28% by chance, 3.2×).
   - After guessing, each square moves **halfway towards its neighbours' average** (5×5 window), twice.
   - Known example squares stay fixed and pull their neighbours.
   - It only uses the model's own guesses plus the allowed examples, **never hidden answers**.
7. **Self-teaching (n ≤ 50).** The model adds its own most confident guesses as extra examples. It hurt at n = 200, so it's not used there.

**Final method per n:** 5, 25 and 50 use advisers + self-teaching + neighbours (`blend_st_sm`); 100 uses advisers + neighbours with a 9×9 window (`blend_sm9`); 200 uses advisers + neighbours with a 5×5 window (`blend_sm`).

---

## 5. The numbers, with proof (all checked against the files)

**Files.** The server folder is `Building_Age_Classification/`. A downloaded copy is on the laptop at `~/Documents/hack4dev/hack4dev_final1/` (it has `runs/` and the scripts). Paths below are relative to that folder.

| What | Baseline | Clive | Source file | Command that made it |
|---|---|---|---|---|
| Madrid, normal test (random 5-fold CV × 5) | 0.628 ± 0.004 | **0.698 ± 0.003** | `runs/lightgbm_improved/results/final_table.csv` (Madrid rows, copied from `runs/lightgbm`); baseline in `runs/development/results/experiments.csv`, experiment `baseline` | `%run final.py --model lgbm` · `%run run_experiment.py --exp baseline` |
| Madrid, strict test (2 km blocks hidden) | 0.579 ± 0.024 | **0.619 ± 0.026** | same | same |
| Amsterdam zero-shot (no examples) | – | 0.496 | `final_table.csv` | – |
| Amsterdam n = 5 | 0.535 ± 0.049 | **0.562 ± 0.042** | `runs/lightgbm_improved/results/final_table.csv` | improved final (below) |
| Amsterdam n = 25 (low-data prize) | 0.600 ± 0.017 | **0.669 ± 0.009** | same | same |
| Amsterdam n = 50 | 0.613 ± 0.008 | **0.693 ± 0.006** | same | same |
| Amsterdam n = 100 | 0.614 ± 0.008 | **0.707 ± 0.006** | same | same |
| Amsterdam n = 200 (peak) | 0.613 ± 0.004 | **0.719 ± 0.005** | same | same |
| Amsterdam average | 0.595 | **0.670** (0.6697) | printed at the end of the improved final run | same |

**The improved final command:**
`%run final.py --model lgbm --methods "5=blend_st_sm,25=blend_st_sm,50=blend_st_sm,100=blend_sm9,200=blend_sm" --reuse-cv runs/lightgbm --run-dir runs/lightgbm_improved`

The methods it used are recorded in `runs/lightgbm_improved/results/final_config.json`.

**Step by step (proof that each idea helped):**

- **Madrid** (`runs/development/results/experiments.csv`):

  | Experiment | What changed | Madrid normal | Madrid strict |
  |---|---|---|---|
  | `baseline` | organisers' method | 0.628 | 0.579 |
  | `v2_lgbm` | new features + LightGBM | 0.663 | 0.609 |
  | `v2_lgbm_nbr` | + neighbourhood features | 0.698 | 0.619 |
  | `v2_lgbm_cov` | + building coverage (didn't help) | 0.666 | – |
  | `percity` | separate city scaling (no change) | 0.628 | – |

- **Amsterdam averages** (`runs/lightgbm/results/experiments.csv`, experiment `tr_sm`, from `%run run_experiment.py --exp tr_sm --skip-cv`):

  | Method | What it is | Average |
  |---|---|---|
  | `blend` | three advisers | 0.638 |
  | `blend_sm3` | + neighbours, 3×3 | 0.660 |
  | `blend_sm` | + neighbours, 5×5 | 0.665 |
  | `blend_sm9` | + neighbours, 9×9 | 0.665 |
  | `blend_st_sm` | + self-teaching + neighbours | 0.669 |

  At n = 200: `blend_st_sm` 0.714 vs `blend_sm` 0.719, so self-teaching hurt there.
  - **Repeatability:** `blend` at n = 25 came out 0.6376 in both the first run and the `tr_sm` re-run.
- **Three advisers vs adviser 1 alone** (with Clive's features): proto average 0.551 vs blend 0.638, about +0.09. This is from `development/.../experiments.csv`, experiment `v2_lgbm_nbr`. Against the organisers' original baseline the advisers gave +0.04 (0.595 → 0.638), and the neighbour step added about +0.03.
- **Six models, same tests** (`runs/comparison/accuracy_table.csv`; print with `%run accuracy_report.py --show`). Accuracy = share of squares right. These are blend, before neighbours.

  | Model | Madrid accuracy | Madrid F1 | Amsterdam accuracy | Amsterdam F1 |
  |---|---|---|---|---|
  | LightGBM (chosen) | 0.701 | 0.698 | 0.645 | 0.638 |
  | sklearn boosting | 0.693 | 0.690 | 0.640 | 0.633 |
  | XGBoost | 0.692 | 0.690 | 0.647 | 0.640 |
  | Random Forest | 0.679 | 0.674 | 0.640 | 0.630 |
  | Extra Trees | 0.672 | 0.661 | 0.641 | 0.630 |
  | Logistic regression | 0.592 | 0.594 | 0.637 | 0.627 |

  **Lesson:** all are within 0.013 in Amsterdam, so the method matters more than the model.
- **Madrid confusion matrix** (`runs/lightgbm_improved/results/madrid_confusion.csv`; rows = true, columns = guess):
  - The diagonal is 0.63 / 0.72 / 0.68 / 0.74.
  - The biggest error is 0.29 (oldest guessed as group 2).
  - Being 3 groups off is only 2–3%.
- **89% neighbours agree, and the class mix (22% vs 11%):** `~/Documents/hack4dev/analysis/FINDINGS.md`, sections B.3 and the class-prior finding. This comes from a read-only laptop analysis (`analysis/part_b_perpixel.py`), so it's **not on the server**.
- **Pixel counts:** printed at the start of every run ("Madrid: loaded from cache (76,263 pixels)").

**The proof cell** (Clive may paste this into the notebook on the server; it only reads saved files, takes 1 second, and trains nothing):

```python
import pandas as pd
R = "runs/"
print(pd.read_csv(R+"lightgbm_improved/results/final_table.csv"))
print(open(R+"lightgbm_improved/results/final_config.json").read())
e = pd.read_csv(R+"development/results/experiments.csv")
print(e[e.experiment=="baseline"][["method","n","f1_mean","f1_std","madrid_random","madrid_spatial"]])
print(e.groupby("experiment")[["madrid_random","madrid_spatial"]].first())
t = pd.read_csv(R+"lightgbm/results/experiments.csv")
print(t[t.experiment=="tr_sm"].pivot_table(index="method", columns="n", values="f1_mean").round(4))
print(pd.read_csv(R+"lightgbm_improved/results/madrid_confusion.csv", index_col=0))
```

---

## 6. The presentation files

- **The official 5 slides:** `~/Documents/hack4dev/Claude outputs/Hack4Dev_Clive_Moono.pptx`. It's the organisers' template, filled in, and has speaker notes on every slide.
  - **Slide 1, cover:** name, "BSc Information Technology, Mulungushi University", and a 147-word abstract. The key numbers are in **teal bold**: 0.698, 0.619, 0.628, 89%, 0.600 → 0.669, 0.595 → 0.670.
  - **Slide 2, "Data preparation and Madrid model":** rows DATA AND LABELS, FEATURES AND MODEL, VALIDATION, plus a small confusion-matrix heatmap.
  - **Slide 3, "Transfer from Madrid to Amsterdam":** rows TRANSFER METHOD (1 · blend of three advisers, 2 · neighbour smoothing with 89%, 3 · self-training for n ≤ 50, and the methods used per n) and FAIR COMPARISON (same 20 random draws, seed 42; the n labelled pixels are never scored; no hidden labels; an honest caveat about choosing per n with a ≥ 0.005 margin, so "~+0.03").
  - **Slide 4, "Macro F1 results and learning curve":**
    - **Left:** a **Jupyter screenshot** of `pd.read_csv("runs/lightgbm_improved/results/final_table.csv")`, showing f1_mean 0.697898, 0.618810, 0.495801, 0.561930, 0.668506, 0.692594, 0.706700, 0.719018. Under it: "Average Amsterdam F1: 0.670 (baseline 0.595)", "Low-data, n = 25: 0.669 (baseline 0.600)", and the baseline's numbers.
    - **Right:** the F1 vs log2(n) chart, with three lines:
      - teal = mine (final)
      - grey dashed = mine before the neighbour step (0.535, 0.638, 0.661, 0.672, 0.686, from `runs/lightgbm/results/final_table.csv`)
      - orange = the organisers' baseline

      Plus a dotted zero-shot line at 0.496 and error bars (± over 20 draws).
  - **Slide 5, "Design decisions and conclusion":**
    - WHAT WORKED: same-year city median + new features (Madrid 0.63 → 0.66), neighbourhood features (0.70), three-adviser blend (~+0.09 over prototypes alone), neighbour smoothing (~+0.03 more).
    - WHAT DID NOT WORK: per-city scaling alone and building coverage (no gain); self-training at n = 200 (slightly worse); swapping the model (6 models within 0.013 in Amsterdam; Madrid accuracy LightGBM 0.70 vs logistic regression 0.59).
    - CONCLUSION: 25 labels per class give 0.669, above the baseline's 0.613 with 200 (8× less labelling); how the model adapts matters more than which model. Next: predict the year as a number, neighbour smoothing that stops at roads and rivers, more cities (e.g. in Africa).
- **Backup deck (21 slides, online):** "Building Age from Space – Hack4Dev 2026" in Clive's Claude artifacts. It has plain-language slides and 4 evidence slides at the end with cropped Jupyter screenshots of every model.
- **Sorted screenshots:** `~/Documents/hack4dev/Claude outputs/screenshots_by_model/` (see `INDEX.md`).
  - Careful: `sklearn_boosting/BEST_sklearn_boosting.png` actually shows the **logistic regression** result (`RESULT cmp_lr`).
  - Careful: `extra_trees/BEST_extra_trees.png` is the all-model accuracy report.
  - sklearn boosting and Extra Trees have no solo screenshot; they're in the all-model one.
- **Other documents in `Claude outputs/`:**
  - `HANDOFF_v3_main_chat.md`: full project history
  - `DRAFT_abstract_justification_slides_v2.md`: abstract (147 words) and justification (282 words)
  - `How_My_Code_Works_v2.pdf`: plain-language guide
  - `PRESENTATION_SCRIPT_and_QA.md`: a longer Q&A. Clive found it too much, so summarise from it rather than sending it to him.

---

## 7. Defence: the 4 magic words (he's already learned these)

- **Fair:** the baseline and he used the same 20 random sets of examples (seed 42), the same scoring, and the same code.
- **Steady:** Madrid was tested 25 times, Amsterdam 20 times per n. At n = 25 the ± is 0.009, while his lead over the baseline is 0.069, about 7× bigger.
- **Repeatable:** the same run gives the same numbers (0.6376 came out twice).
- **Honest:**
  - He uses the strict test too.
  - The model never sees the hidden answers.
  - He admits n = 5 is shaky (± 0.04).
  - He says "about +0.03".
  - He admits the neighbour step helps less if test squares have no neighbours.
  - Amsterdam 0.719 vs Madrid 0.698 isn't a fair comparison, because Amsterdam gets examples and neighbours.

**The 3 most likely questions, with simple answers:**
1. *"Why 0.698 in one test and 0.619 in the other?"* → "Neighbouring squares look alike. In the normal test a neighbour can be in the study pile, like copying. The strict test hides whole 2 km areas, so it's more honest, and I beat the baseline on both."
2. *"Isn't the neighbour step cheating?"* → "No. It uses only the model's own guesses and the examples I'm allowed to see. Hidden answers are never used, and the examples aren't scored."
3. *"How do you know it's not luck?"* → "Same examples for both, repeated 20 times. The gain is much bigger than the wobble, and it shows up at every n and with all 3 neighbourhood sizes."

**If he doesn't know an answer:** "Good question. I didn't test that directly, so I don't want to guess."

**If asked whether he wrote it himself:** be honest. "I used AI tools to help write and debug the code and to learn the methods. I ran the experiments, chose what to keep using the results, and I can explain every step."

## 8. Next steps for you (Claude Code)

1. Say hi briefly. Confirm slides 1–3 are done and ask him to send **slide 4** (or offer to go ahead, since its content is in §6).
2. Coach slides 4 and 5 in the format from §2.
3. Do a full 5-minute run-through: one short script per slide, about 40–70 s each, about 5 min in total.
4. Drill the 3 likely questions. Then tell him to **sleep**.
5. Optional, only if he asks: verify any number by reading the CSVs in `hack4dev_final1/runs/` (read-only).
