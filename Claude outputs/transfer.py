"""
transfer.py  -  Deliverable 2: adapt the Madrid (Stage 1) model to Amsterdam using
n labelled Amsterdam pixels per class, with a fixed random seed.

Usage (Terminal, inside Building_Age_Classification; run final.py first):

    python transfer.py --n 25                    # the winner (LightGBM), runs/lightgbm/
    python transfer.py --n 25 --model xgb        # XGBoost, runs/xgboost/
    python transfer.py --n 5 --seed 7 --method recal

It:
  1. loads runs/<model folder>/models/stage1.joblib (the Madrid model)
  2. builds Amsterdam features (Amsterdam's own year medians and scaling - no labels used)
  3. draws n labelled pixels per class with the given seed
  4. adapts the model (method: proto / recal / stack / blend)
  5. reports macro F1 on all the other Amsterdam pixels
  6. saves runs/<model folder>/models/amsterdam_n{n}_seed{seed}.joblib
"""
import argparse
import json
import os

import joblib
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # find bac.py next to this script
import bac


def default_method(n, root):
    """Use the per-n choice saved by final.py, else 'blend'."""
    try:
        with open(os.path.join(root, "results", "final_config.json")) as f:
            return json.load(f)["methods_per_n"].get(str(n), "blend")
    except Exception:
        return "blend"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="labelled Amsterdam pixels per class")
    ap.add_argument("--seed", type=int, default=bac.SEED)
    ap.add_argument("--method", default=None, choices=["proto", "recal", "stack", "blend", "blend_em", "blend_tp", "blend_st", "st_only", "blend_sm", "blend_sm3", "blend_sm9", "blend_st_sm"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "xgb", "rf", "et", "hgb", "lr"],
                    help="which model's folder under runs/ to use (default: lgbm = the winner)")
    ap.add_argument("--stage1", default=None, help="default: runs/<model folder>/models/stage1.joblib")
    ap.add_argument("--smoke", action="store_true",
                    help="use runs/<model folder>/smoke/ and a small Amsterdam sample")
    ap.add_argument("--run-dir", default=None,
                    help="folder of a final.py run (e.g. runs/lightgbm_improved); default runs/<model folder>")
    a = ap.parse_args()
    if a.stage1:                       # save next to the model that was given
        root = os.path.dirname(os.path.dirname(os.path.abspath(a.stage1)))
    else:
        root = a.run_dir or bac.run_dir(a.model, a.smoke)
        a.stage1 = os.path.join(root, "models", "stage1.joblib")
    if not os.path.exists(a.stage1):
        raise SystemExit(f"No Madrid model at {a.stage1}. Run final.py --model {a.model}"
                         + (" --smoke" if a.smoke else "") + " first.")
    method = a.method or default_method(a.n, root)

    s1 = joblib.load(a.stage1)
    da = bac.load_city_cached(f"{a.data}/amsterdam_data.parquet", s1.extra_clean)
    if a.smoke:
        da = bac.subsample(da, 2000)
    adapted, support = bac.adapt(s1, da, a.n, seed=a.seed, method=method)

    pred = adapted.predict(da)
    q = np.ones(len(pred), bool)
    q[support] = False
    f1 = f1_score(da["y"][q], pred[q], average="macro")
    print(f"n={a.n} per class, seed={a.seed}, method={method}")
    print(f"Macro F1 on the {q.sum():,} Amsterdam pixels not used for adaptation: {f1:.4f}")
    cm = confusion_matrix(da["y"][q], pred[q], labels=bac.CLASSES).astype(float)
    print("Confusion matrix (rows = true class, each row sums to 1):")
    print(np.round(cm / cm.sum(1, keepdims=True), 2))

    os.makedirs(os.path.join(root, "models"), exist_ok=True)
    path = os.path.join(root, "models", f"amsterdam_n{a.n}_seed{a.seed}.joblib")
    joblib.dump(adapted, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
