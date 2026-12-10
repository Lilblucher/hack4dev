"""
final.py  -  the final, fixed-seed run that produces the numbers and figures for the slides.

Usage (notebook cell or Terminal, inside Building_Age_Classification):

    %run final.py --model lgbm            # the winner: v2 features + 5x5 neighbours + blend
    %run final.py --model xgb --smoke     # quick 2-minute rehearsal with XGBoost

Defaults = the winning setup (v2 features, 5x5 neighbours, per-city scaling, blend, seed 42).
Everything is written to runs/<model folder>/ (smoke runs: runs/<model folder>/smoke/):
    models/stage1.joblib            the trained Madrid model (deliverable 1)
    results/final_table.csv         Madrid F1 + Amsterdam F1 per n, mean and std (slide table)
    results/final_draws.csv         every single draw's F1 (for error bars / appendix)
    results/madrid_confusion.csv    Madrid confusion-matrix proportions
    results/final_config.json       the settings used
    results/f1_vs_log2n.png         the required plot: F1 (+/- std) vs log2(n)
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # find bac.py next to this script
import bac


def parse_methods(s):
    """'blend' -> same method for every n;  '5=recal,25=blend' -> per-n choice."""
    if "=" not in s:
        return {n: s for n in bac.SHOTS}
    out = {}
    for part in s.split(","):
        n, m = part.split("=")
        out[int(n)] = m.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--fset", default="v2", choices=["base", "v2"])
    ap.add_argument("--scaling", default="percity", choices=["percity", "madrid"])
    ap.add_argument("--model", default="lgbm", choices=["rf", "hgb", "lgbm", "xgb", "et", "lr"])
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--nbr", type=int, default=5, help="neighbourhood window (0 = off)")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--methods", default="blend")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=5, help="repeats of 5-fold Madrid CV")
    ap.add_argument("--seed", type=int, default=bac.SEED)
    ap.add_argument("--smoke", action="store_true",
                    help="quick check on a small sample; writes to runs/<model>/smoke/")
    ap.add_argument("--run-dir", default=None, help="output folder (default: runs/<model folder>)")
    ap.add_argument("--weighting", default="none", choices=["none", "boundary", "coverage"],
                    help="extra learning weights for the Madrid model (see bac.training_weights)")
    ap.add_argument("--reuse-cv", default=None, metavar="FOLDER",
                    help="copy the Madrid test scores from an earlier final run in FOLDER (e.g. runs/lightgbm) "
                         "instead of recomputing them; only valid when the Madrid model is unchanged")
    a = ap.parse_args()

    if a.model == "lgbm" and not bac.HAS_LGBM:
        print("NOTE: lightgbm not installed -> using 'hgb'")
        a.model = "hgb"
    shots = [5, 25, 50] if a.smoke else bac.SHOTS
    if a.smoke:
        a.repeats, a.draws = 1, 2
    per_n = {n: m for n, m in parse_methods(a.methods).items() if n in shots}
    root = a.run_dir or bac.run_dir(a.model, a.smoke)
    MD, RD = _os.path.join(root, "models"), _os.path.join(root, "results")
    os.makedirs(MD, exist_ok=True)
    os.makedirs(RD, exist_ok=True)
    print(f"    output folder: {root}")
    t0 = time.time()
    print(f"=== FINAL RUN  config: {vars(a)}")

    dm = bac.load_city_cached(f"{a.data}/madrid_train.parquet", a.clean)
    da = bac.load_city_cached(f"{a.data}/amsterdam_data.parquet", a.clean)
    if a.smoke:
        dm, da = bac.subsample(dm, 3000), bac.subsample(da, 2000)
        print(f"SMOKE TEST: {len(dm['y'])} Madrid / {len(da['y'])} Amsterdam pixels, n in {shots}")

    # ---- Stage 1: Madrid model -------------------------------------------------
    s1 = bac.Stage1(a.fset, a.model, a.coverage, a.nbr, a.clean, a.scaling, a.seed, a.weighting)
    Xm_raw, names, _ = bac.build_features(dm, a.fset, None, a.coverage, a.nbr)
    Xa_raw, _, _ = bac.build_features(da, a.fset, None, a.coverage, a.nbr)
    Xm, Xa, _, _ = bac.scale_pair(Xm_raw, Xa_raw, a.scaling)

    extra_w = None if a.weighting == "none" else bac.training_weights(dm, dm["y"], a.weighting)
    if a.reuse_cv:
        t = pd.read_csv(_os.path.join(a.reuse_cv, "results", "final_table.csv"))
        cmat = pd.read_csv(_os.path.join(a.reuse_cv, "results", "madrid_confusion.csv"), index_col=0).values
        cv = dict(random_mean=float(t.iloc[0]["f1_mean"]), random_std=float(t.iloc[0]["f1_std"]),
                  spatial_mean=float(t.iloc[1]["f1_mean"]), spatial_std=float(t.iloc[1]["f1_std"]),
                  confusion=cmat)
        print(f"[{bac._t()}] Madrid test scores copied from {a.reuse_cv} (Madrid model unchanged): "
              f"{cv['random_mean']:.4f} / spatial {cv['spatial_mean']:.4f}")
    else:
        print(f"[{bac._t()}] Madrid cross-validation ({a.repeats} x 5-fold + spatial) ...")
        cv = bac.madrid_cv(Xm, dm["y"], dm["px"], dm["py"], a.model, folds=3 if a.smoke else 5,
                           repeats=a.repeats, spatial=True, seed=a.seed, extra_w=extra_w)

    print(f"[{bac._t()}] training the final Madrid model on all Madrid pixels ...")
    s1.fit(dm)
    joblib.dump(s1, f"{MD}/stage1.joblib")
    print(f"    saved {MD}/stage1.joblib")

    # ---- Stage 2: Amsterdam transfer -------------------------------------------
    methods = sorted(set(per_n.values()))
    tr, zero = bac.transfer_eval(Xa, da["y"], s1.model, methods=methods, shots=shots,
                                 draws=a.draws, seed=a.seed, Xm=Xm, ym=dm["y"],
                                 model_name=a.model, joint_draws=a.draws,
                                 px=da["px"], py=da["py"])
    chosen = {n: tr[per_n[n]][n] for n in shots}

    # ---- Write results ----------------------------------------------------------
    rows = [dict(setting="Madrid (random 5-fold CV)", n="", method=a.model,
                 f1_mean=cv["random_mean"], f1_std=cv["random_std"]),
            dict(setting="Madrid (spatial-block CV)", n="", method=a.model,
                 f1_mean=cv["spatial_mean"], f1_std=cv["spatial_std"]),
            dict(setting="Amsterdam zero-shot", n=0, method="zero", f1_mean=zero, f1_std=0.0)]
    for n in shots:
        rows.append(dict(setting=f"Amsterdam n={n}", n=n, method=per_n[n],
                         f1_mean=np.mean(chosen[n]), f1_std=np.std(chosen[n])))
    table = pd.DataFrame(rows)
    table.to_csv(f"{RD}/final_table.csv", index=False)

    draws = [dict(method=m, n=n, draw=i, f1=f) for m in tr for n in tr[m] for i, f in enumerate(tr[m][n])]
    pd.DataFrame(draws).to_csv(f"{RD}/final_draws.csv", index=False)
    pd.DataFrame(cv["confusion"], index=[f"true_{c}" for c in bac.CLASSES],
                 columns=[f"pred_{c}" for c in bac.CLASSES]).round(4).to_csv(f"{RD}/madrid_confusion.csv")
    with open(f"{RD}/final_config.json", "w") as f:
        json.dump({**vars(a), "methods_per_n": per_n, "n_features": len(names)}, f, indent=2)

    bac.plot_f1_vs_n(chosen, cv, zero, title="Amsterdam macro F1 vs log2(n)",
                     path=f"{RD}/f1_vs_log2n.png")

    print("\n=== FINAL TABLE (for the slides)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    avg = np.mean([np.mean(chosen[n]) for n in shots])
    print(f"\nAverage Amsterdam F1 over n = {avg:.4f}   |  low-data prize (n=25): {np.mean(chosen[25]):.4f}")
    print(f"Done in {time.time() - t0:.0f}s, peak memory {bac.peak_memory_gb():.1f} GB")


if __name__ == "__main__":
    main()
