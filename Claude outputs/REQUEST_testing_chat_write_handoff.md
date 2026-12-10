# Main chat → testing/server chat: please write a handoff file for a new chat

Written by the main chat, Thu 22 Oct 2026. Clive carries this file. His chats are getting too long, so each one is moving to a fresh chat.

## What I'm asking you to do

Write **one markdown file** named `HANDOFF_v3_testing_chat.md` and give it to Clive to download. He'll paste it into a **new testing chat**, so that chat must be able to continue from it alone, without this conversation.

**Rules for the file:**
- Plain language. Clive is new to ML and statistics.
- "I/my" only, never "we/our". He works alone.
- For every command you list, say what it does.
- Don't invent anything. Only include what actually happened in this chat. Mark anything uncertain as uncertain.

## What the file must contain

1. **Working rules.** The new chat guides Clive on the JupyterLab server and never acts without his approval. Script changes go to **Claude Code on his laptop**, not this chat. The main chat writes the slides and documents. Clive carries `.md` files between the chats.
2. **Server setup.**
   - The URL `dsrh2026-mu-4.idia.ac.za/user/participant-d5` and the folder `Building_Age_Classification/`.
   - The folder layout: `data/`, `cache/`, the scripts, `experiments.ipynb`, and `runs/` with all its subfolders.
   - Resources and limits: CPUs, memory, typical peak memory.
3. **How things are run.**
   - `%run` in a notebook cell vs `python` in the Terminal.
   - **Kernel → Restart Kernel** after every upload. The `px` TypeError happened because the restart was missed.
   - Smoke tests first, and how long each kind of run takes.
4. **Everything that has been run, in order.** For each run: the command, the output folder, its key numbers, and its status (done / not done):
   - the baseline
   - the development experiments
   - `final.py` LightGBM (`runs/lightgbm`, the fallback)
   - the six-model comparison
   - `accuracy_report.py`
   - `tr_sm`
   - the improved final (`runs/lightgbm_improved`)
   - `transfer.py --n 25` for both run folders
   - `tr_new`, if it ran
5. **The final numbers** from `runs/lightgbm_improved/results/final_table.csv`: the per-n methods and the F1 values at each n. The n=25 line from `transfer.py`, if it ran.
6. **Errors met and their fixes.** For example:
   - the LightGBM hang
   - `--smoke` not recognised
   - `module 'bac' has no attribute 'run_dir'`
   - `Unknown experiment`
   - `transfer_eval() got an unexpected keyword argument 'px'`
   - wrong output folders
   - stray `runs/lightgbm/runs/lightgbm` folders
7. **The state of the archives** and where each is saved on the laptop:
   - `hack4dev_results.tar.gz`
   - `hack4dev_final.tar.gz` (the fallback)
   - `hack4dev_final_improved.tar.gz`: was it created and downloaded?
8. **Freeze status.** Is modelling frozen (after about 14:00)? Anything left to do on the server?
9. **What to prepare for submission and Friday.** Which exact files from the server go into the submission:
   - the models in `runs/lightgbm_improved/models/`
   - the scripts
   - `final_table.csv`, `f1_vs_log2n.png`
   - `predict.py` usage with `--context`
10. **Open questions.** For example, the organiser question: do the hidden test squares come with their neighbours?

## Context from the main chat (to include in section 8/9)

- **Final chosen:** `runs/lightgbm_improved`, with no rerun.
  - Methods: 5/25/50 = `blend_st_sm`, 100 = `blend_sm9`, 200 = `blend_sm`.
  - Amsterdam average 0.670; n=25 0.669; peak 0.719.
  - Madrid unchanged: 0.698 random CV, 0.619 spatial CV.
- **Fallback:** `runs/lightgbm` (blend only, average 0.638). Don't delete it.
- **Done in the main chat:** the slides, abstract, justification and plain-language PDF are all updated with these numbers.
- **Presentation:** Friday morning.

When the file is ready, tell Clive to download it into `/home/clive/Documents/hack4dev/Claude outputs/`.
