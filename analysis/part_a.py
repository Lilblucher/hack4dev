"""
Part A: read the results archive (NO training, read-only).
Outputs written into analysis/.
Run: python analysis/part_a.py   (from ~/Documents/hack4dev)
"""
import glob, os, json
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRACTED = os.path.join(HERE, "extracted", "runs")
OUT = HERE

# ---------------------------------------------------------------------------
# A.2  Combine every runs/*/results/experiments.csv into one table.
# ---------------------------------------------------------------------------
rows = []
for f in sorted(glob.glob(os.path.join(EXTRACTED, "*", "results", "experiments.csv"))):
    run = f.split(os.sep)[-3]          # e.g. "lightgbm", "development"
    df = pd.read_csv(f)
    df.insert(0, "run", run)
    rows.append(df)
allexp = pd.concat(rows, ignore_index=True)

# drop quick smoke-test rows
smoke = allexp["experiment"].astype(str).str.endswith("_SMOKE")
combined = allexp[~smoke].copy()
combined.to_csv(os.path.join(OUT, "combined_experiments.csv"), index=False)
print(f"[A.2] combined table: {len(combined)} rows "
      f"({smoke.sum()} _SMOKE rows dropped) -> combined_experiments.csv")
print("      runs present:", sorted(combined['run'].unique()))
print("      experiments present:", sorted(combined['experiment'].dropna().unique()))

# ---------------------------------------------------------------------------
# A.5 check: are the new server experiments (tr_new / w_boundary / w_coverage) here?
# ---------------------------------------------------------------------------
new_tags = ["tr_new", "boundary", "coverage", "w_boundary", "w_coverage",
            "blend_em", "blend_tp", "blend_st", "st_only"]
found_new = {t: int(combined["experiment"].astype(str).str.contains(t).sum()
                     + combined["method"].astype(str).str.contains(t).sum())
             for t in new_tags}
print("\n[A.5] new-experiment tags found in this archive:")
for t, c in found_new.items():
    print(f"      {t:14s}: {c}")

# ---------------------------------------------------------------------------
# A.3  Per-method comparison on the FINAL feature set (v2_lgbm_nbr = v2 + 5x5 nbr).
#      final_draws.csv holds draw-level F1 for BLEND ONLY, so a true paired
#      draw-by-draw test vs other methods is impossible from this archive.
#      We give the aggregate per-method comparison + blend draw-level stats.
# ---------------------------------------------------------------------------
nbr = combined[combined["experiment"] == "v2_lgbm_nbr"]
pivot = nbr.pivot_table(index="n", columns="method", values="f1_mean")
pivot = pivot[["proto", "recal", "stack", "blend"]]
print("\n[A.3] v2_lgbm_nbr  F1_mean by method x n (final feature set):")
print(pivot.round(4).to_string())

best = pivot.idxmax(axis=1)
print("\n      best method per n:")
for n in pivot.index:
    gap = pivot.loc[n, "blend"] - pivot.drop(columns="blend").loc[n].max()
    print(f"      n={n:>3}: best={best[n]:5s}  "
          f"blend={pivot.loc[n,'blend']:.4f}  "
          f"blend-minus-2nd={gap:+.4f}")
pivot.round(4).to_csv(os.path.join(OUT, "method_by_n_v2_lgbm_nbr.csv"))

# draw-level stats for blend (final run)
draws = pd.read_csv(os.path.join(EXTRACTED, "lightgbm", "results", "final_draws.csv"))
print("\n[A.3b] blend draw-level spread (final_draws.csv, 20 draws each):")
g = draws.groupby("n")["f1"].agg(["mean", "std", "min", "max"])
g["range"] = g["max"] - g["min"]
print(g.round(4).to_string())
print("      NOTE: final_draws.csv has method='blend' ONLY -> cannot do a paired")
print("            draw-by-draw blend-vs-other-method test from this archive.")

# ---------------------------------------------------------------------------
# A.4  Madrid confusion matrix.
# ---------------------------------------------------------------------------
cm = pd.read_csv(os.path.join(EXTRACTED, "lightgbm", "results", "madrid_confusion.csv"),
                 index_col=0)
print("\n[A.4] Madrid confusion matrix (row=true class, values=row-normalised):")
print(cm.to_string())
# biggest off-diagonal confusions
offdiag = []
for i, tr in enumerate(cm.index):
    for j, pr in enumerate(cm.columns):
        if i != j:
            offdiag.append((tr, pr, cm.iloc[i, j]))
offdiag.sort(key=lambda x: -x[2])
print("      top confusions:",
      ", ".join(f"{a}->{b.replace('pred_','')}:{v:.0%}" for a, b, v in offdiag[:4]))

# ---------------------------------------------------------------------------
# A.1 recap: the headline final table.
# ---------------------------------------------------------------------------
ft = pd.read_csv(os.path.join(EXTRACTED, "lightgbm", "results", "final_table.csv"))
print("\n[A.1] final_table.csv:")
print(ft.to_string(index=False))
print("\nPart A done.")
