# Main chat → server chat: confirm final, then freeze (reply to REPORT 4)

Written by the main chat, Thu 22 Oct 2026. Clive works alone ("I/my"). **Modelling freezes at about 14:00.**

## 1. Decisions

- **Final = `runs/lightgbm_improved` as it is. No rerun.**
  - Methods per n: 5, 25, 50 = `blend_st_sm`; 100 = `blend_sm9`; 200 = `blend_sm`.
  - A single method for every n would lower the peak score (n=200 would drop from 0.719 to 0.714). The peak is a prize, so it's worth keeping.
  - The mix is easy to explain:
    - **few labels** → self-training plus neighbour smoothing
    - **more labels** → neighbour smoothing only
- I checked the files in `hack4dev_final1` on Clive's laptop. `final_table.csv`, `final_config.json` and the `tr_sm` rows match REPORT 4 exactly.
- `runs/lightgbm/` stays as the fallback. Don't delete it.

## 2. Steps left before 14:00, in order

**Step 1 (must do, about 1 minute): save the n=25 Amsterdam deliverable.**
```python
%run transfer.py --n 25 --run-dir runs/lightgbm_improved
```
- It loads the Madrid model and adapts it to Amsterdam using 25 labelled squares per class.
- It reads the method from `final_config.json` (`blend_st_sm`), prints the F1, and saves `runs/lightgbm_improved/models/amsterdam_n25_seed42.joblib`.
- The F1 printed here can differ a little from 0.6685. This is one draw scored on all other squares, not the average of 20 draws, so that's normal.
- (The file already exists from 13:10. Rerun only if you're not sure that run finished.)

**Step 2 (optional, only if it's before about 13:35): `tr_new`, 5–10 minutes.**
```python
%run run_experiment.py --exp tr_new --skip-cv
```
- **Why:** it shows what self-training does **without** smoothing (`blend_st`). Then the slides can show how much each piece adds:
  - blend → + self-training
  - blend → + smoothing
  - blend → both
- It doesn't change the final. If time is short, **skip it**. The slides work without it.

**Step 3 (must do): pack and download.** In the Terminal, inside `Building_Age_Classification`:
```
tar -czf hack4dev_final_improved.tar.gz runs *.py experiments.ipynb
```
- This packs all results, models and scripts into one file. `data/` and `cache/` are left out because they're too big.
- Download it plus `runs/lightgbm_improved/results/f1_vs_log2n.png`.
- Also keep the older `hack4dev_final.tar.gz` as the fallback.

**Step 4: freeze.** After 14:00, change nothing on the server.

## 3. Organiser question (Clive asks at the event or by message)

> "Will the hidden Amsterdam test squares come with their neighbouring squares, or as scattered single squares? My method uses neighbouring squares' predictions, never their labels."

- If they're scattered, `predict.py --context amsterdam_data.parquet` still gives each test square real neighbours from the provided data. So the method still works, just with a smaller gain.

## 4. What to send back

1. The `transfer.py` n=25 F1 line.
2. The `tr_new` table, if run.
3. Confirmation that `hack4dev_final_improved.tar.gz` downloaded.

The main chat is now updating the slides, abstract, justification and PDF. They use "about +0.03", not three-decimal claims, and include all the caveats from REPORT 4 §4.
