"""Plots for the findings (read-only). -> analysis/*.png"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "extracted", "runs")

draws = pd.read_csv(os.path.join(EX, "lightgbm", "results", "final_draws.csv"))
g = draws.groupby("n")["f1"].agg(["mean", "std"])
ns = g.index.to_numpy(); x = np.log2(ns)

# organiser baseline (from brief) and our zero-shot
base = {5: 0.535, 25: 0.600, 50: 0.613, 100: 0.614, 200: 0.613}
zero = 0.4958

fig, ax = plt.subplots(figsize=(7, 5))
ax.errorbar(x, g["mean"], yerr=g["std"], marker="o", capsize=4, lw=2,
            color="#2980b9", label="LightGBM blend (mine)")
ax.plot(x, [base[n] for n in ns], marker="s", ls="--", color="#e67e22",
        label="organiser baseline (RF+proto)")
ax.axhline(zero, ls=":", color="#7f8c8d", label=f"my zero-shot {zero:.3f}")
ax.set_xticks(x); ax.set_xticklabels(ns)
ax.set_xlabel("labelled Amsterdam pixels per class  (log2 scale)")
ax.set_ylabel("macro F1"); ax.set_title("Amsterdam transfer: F1 vs n")
ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig(os.path.join(HERE, "f1_vs_log2n_mine.png"), dpi=120); plt.close(fig)

# method comparison on v2_lgbm_nbr
dev = pd.read_csv(os.path.join(EX, "development", "results", "experiments.csv"))
nbr = dev[dev["experiment"] == "v2_lgbm_nbr"]
piv = nbr.pivot_table(index="n", columns="method", values="f1_mean")[["proto", "recal", "stack", "blend"]]
fig, ax = plt.subplots(figsize=(7, 5))
cols = {"proto": "#95a5a6", "recal": "#27ae60", "stack": "#8e44ad", "blend": "#2980b9"}
for m in piv.columns:
    ax.plot(np.log2(piv.index), piv[m], marker="o", label=m, color=cols[m], lw=2)
ax.set_xticks(np.log2(piv.index)); ax.set_xticklabels(piv.index)
ax.set_xlabel("labelled pixels per class (log2)"); ax.set_ylabel("macro F1")
ax.set_title("Transfer method vs n (v2 + 5x5 nbr)"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "method_comparison_mine.png"), dpi=120); plt.close(fig)
print("saved f1_vs_log2n_mine.png, method_comparison_mine.png")

# class proportions Madrid vs Amsterdam (prior shift)
mad = {1: 13794, 2: 27152, 3: 18672, 4: 16645}
ams = {1: 7568, 2: 8802, 3: 6745, 4: 2877}
mp = np.array([mad[c] for c in (1, 2, 3, 4)]); mp = mp / mp.sum()
ap = np.array([ams[c] for c in (1, 2, 3, 4)]); ap = ap / ap.sum()
fig, ax = plt.subplots(figsize=(6.5, 4.5))
w = 0.38; xc = np.arange(4)
ax.bar(xc - w/2, mp*100, w, label="Madrid (train)", color="#2980b9")
ax.bar(xc + w/2, ap*100, w, label="Amsterdam (target)", color="#e67e22")
ax.set_xticks(xc); ax.set_xticklabels(["Class 1", "Class 2", "Class 3", "Class 4"])
ax.set_ylabel("% of pixels"); ax.set_title("Class-proportion shift (motivates prior correction)")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(HERE, "class_prior_shift.png"), dpi=120); plt.close(fig)
print("class priors  Madrid:", (mp*100).round(1), " Amsterdam:", (ap*100).round(1))
