"""
accuracy_report.py  -  plain ACCURACY (share of squares put in the right age group) for every model,
next to macro F1, with exactly the same inputs as the model comparison:
v2 features + 5x5 neighbours, per-city scaling, class-balanced training, 'blend' transfer,
the same 20 random Amsterdam picks per n (seed 42).

Usage (notebook cell, inside Building_Age_Classification):

    %run accuracy_report.py --models lgbm            # one model (~10 min)
    %run accuracy_report.py --models xgb rf          # several, one after another
    %run accuracy_report.py --smoke                  # 1-minute code check on a small sample
    %run accuracy_report.py --show                   # just print the table saved so far

Madrid: 5-fold random cross-validation (1 repeat). Amsterdam: n = 5, 25, 50, 100, 200 labelled
squares per class, 20 random picks each; scored on all other Amsterdam squares.
Each finished model is appended to runs/comparison/accuracy_table.csv immediately, so nothing
is lost if a later model is interrupted. No models are saved.
"""
import argparse
import os as _os
import sys as _sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # find bac.py next to this script
import bac

NAMES = {"lgbm": "LightGBM", "xgb": "XGBoost", "hgb": "sklearn boosting", "rf": "Random Forest",
         "et": "Extra Trees", "lr": "Logistic regression"}


def show(path):
    if not _os.path.exists(path):
        print("No accuracy results saved yet.")
        return None
    t = pd.read_csv(path).drop_duplicates("model", keep="last").set_index("model")
    acc_cols = (["madrid_acc"] + [c for c in t.columns if c.startswith("ams_acc_n") and not c.endswith("_std")]
                + ["ams_acc_avg"])
    f1_cols = ["madrid_f1"] + [c for c in t.columns if c.startswith("ams_f1_n")] + ["ams_f1_avg"]
    print("\nACCURACY (share of squares in the right age group):")
    print(t[acc_cols].round(3).sort_values("ams_acc_avg", ascending=False).to_string())
    print("\nMACRO F1 (the competition score, for comparison):")
    print(t[f1_cols].round(3).sort_values("ams_f1_avg", ascending=False).to_string())
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lgbm", "xgb", "hgb", "rf", "et", "lr"],
                    choices=list(NAMES))
    ap.add_argument("--data", default="data")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--smoke", action="store_true", help="quick code check on a small sample")
    ap.add_argument("--show", action="store_true", help="only print the saved table")
    a = ap.parse_args()

    out = _os.path.join("runs", "comparison", "smoke" if a.smoke else "", "accuracy_table.csv")
    if a.show:
        show(out)
        return

    shots, folds, draws = bac.SHOTS, a.folds, a.draws
    t0 = time.time()
    dm = bac.load_city_cached(f"{a.data}/madrid_train.parquet")
    da = bac.load_city_cached(f"{a.data}/amsterdam_data.parquet")
    if a.smoke:
        dm, da = bac.subsample(dm, 3000), bac.subsample(da, 2000)
        shots, folds, draws = [5, 25, 50], 3, 2
        print(f"SMOKE TEST: {len(dm['y'])} Madrid / {len(da['y'])} Amsterdam squares")

    # Features once, shared by every model (same as the comparison runs)
    Xm, _, _ = bac.build_features(dm, "v2", None, False, 5)
    Xa, _, _ = bac.build_features(da, "v2", None, False, 5)
    Xm, Xa, _, _ = bac.scale_pair(Xm, Xa, "percity")
    ym, ya = dm["y"], da["y"]
    print(f"[{bac._t()}] features ready: {Xm.shape[1]} per square ({time.time() - t0:.0f}s)\n", flush=True)

    _os.makedirs(_os.path.dirname(out), exist_ok=True)
    for model in a.models:
        if model == "lgbm" and not bac.HAS_LGBM or model == "xgb" and not bac.HAS_XGB:
            print(f"SKIP {NAMES[model]}: library not installed")
            continue
        tm = time.time()
        print(f"=== {NAMES[model]} ===", flush=True)
        # ---- Madrid: random k-fold ---------------------------------------------------------
        accs, f1s = [], []
        skf = StratifiedKFold(folds, shuffle=True, random_state=bac.SEED)
        for k, (tr, va) in enumerate(skf.split(Xm, ym)):
            p = bac.fit_model(model, Xm[tr], ym[tr]).predict(Xm[va])
            accs.append(accuracy_score(ym[va], p)); f1s.append(f1_score(ym[va], p, average="macro"))
            print(f"  [{bac._t()}] Madrid fold {k + 1}/{folds}: accuracy {accs[-1]:.3f} | macro F1 {f1s[-1]:.3f}",
                  flush=True)
        row = dict(model=NAMES[model], code=model,
                   madrid_acc=np.mean(accs), madrid_acc_std=np.std(accs),
                   madrid_f1=np.mean(f1s), madrid_f1_std=np.std(f1s))
        # ---- Amsterdam: same picks as transfer_eval ----------------------------------------
        M = bac.fit_model(model, Xm, ym)
        La = bac._logp(bac.madrid_model_proba(M, Xa))
        row["zero_shot_acc"] = accuracy_score(ya, La.argmax(1) + 1)
        a_acc, a_f1 = [], []
        for n in shots:
            acc_n, f1_n = [], []
            for d in range(draws):
                rng = np.random.default_rng(bac.SEED + 1000 * n + d)
                s = bac.sample_support(ya, n, rng)
                q = np.ones(len(ya), bool); q[s] = False
                P = bac.transfer_predict("blend", Xa[s], ya[s], Xa[q], La[s], La[q])
                pred = P.argmax(1) + 1
                acc_n.append(accuracy_score(ya[q], pred)); f1_n.append(f1_score(ya[q], pred, average="macro"))
            row[f"ams_acc_n{n}"], row[f"ams_acc_n{n}_std"] = np.mean(acc_n), np.std(acc_n)
            row[f"ams_f1_n{n}"] = np.mean(f1_n)
            a_acc.append(np.mean(acc_n)); a_f1.append(np.mean(f1_n))
            print(f"  [{bac._t()}] Amsterdam n={n:>3}: accuracy {np.mean(acc_n):.3f} +/- {np.std(acc_n):.3f}"
                  f" | macro F1 {np.mean(f1_n):.3f}", flush=True)
        row["ams_acc_avg"], row["ams_f1_avg"] = np.mean(a_acc), np.mean(a_f1)
        pd.DataFrame([row]).to_csv(out, mode="a", header=not _os.path.exists(out), index=False)
        print(f"  {NAMES[model]}: Madrid accuracy {row['madrid_acc']:.3f}, Amsterdam average accuracy "
              f"{row['ams_acc_avg']:.3f}  ({time.time() - tm:.0f}s)  -> saved to {out}\n", flush=True)

    show(out)
    print(f"\nDone in {time.time() - t0:.0f}s, peak memory {bac.peak_memory_gb():.1f} GB")


if __name__ == "__main__":
    main()
