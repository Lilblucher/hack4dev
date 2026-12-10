"""
run_experiment.py  -  run ONE named experiment and append its results to
                      runs/<model folder>/results/experiments.csv

Usage (from a Terminal, inside the Building_Age_Classification folder):

    python run_experiment.py --exp baseline --smoke     # quick test, a few minutes
    python run_experiment.py --exp baseline             # full run
    python run_experiment.py --list                     # show all experiments

Where results go:
    model comparison (cmp_*, v2_lgbm_nbr)  -> runs/<model>/results/experiments.csv
    early tests (baseline, percity, ...)    -> runs/development/results/experiments.csv
    --smoke runs                            -> .../smoke/results/experiments.csv

Each experiment = a feature set + a scaling choice + a model + transfer methods.
Every run prints timings, peak memory and a results table at the end.
"""
import argparse
import time

import numpy as np

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # find bac.py next to this script
import bac

ALL_METHODS = ("proto", "recal", "stack", "blend")

EXPERIMENTS = {
    # name:          (features, scaling,  model,  coverage, neighbours, methods)
    "baseline":      ("base", "madrid",  "rf",   False, 0, ("proto",)),
    "percity":       ("base", "percity", "rf",   False, 0, ("proto",)),
    "base_methods":  ("base", "percity", "rf",   False, 0, ALL_METHODS),
    "v2_rf":         ("v2",   "percity", "rf",   False, 0, ALL_METHODS),
    "v2_hgb":        ("v2",   "percity", "hgb",  False, 0, ALL_METHODS),
    "v2_lgbm":       ("v2",   "percity", "lgbm", False, 0, ALL_METHODS),
    "v2_lgbm_cov":   ("v2",   "percity", "lgbm", True,  0, ALL_METHODS),
    "v2_lgbm_nbr":   ("v2",   "percity", "lgbm", False, 5, ALL_METHODS),
    "v2_lgbm_joint": ("v2",   "percity", "lgbm", False, 0, ("joint",)),
    # Model comparison: identical inputs to the winner (v2 + 5x5 neighbours), only the model changes
    "cmp_xgb":       ("v2",   "percity", "xgb",  False, 5, ALL_METHODS),
    "cmp_rf":        ("v2",   "percity", "rf",   False, 5, ALL_METHODS),
    "cmp_et":        ("v2",   "percity", "et",   False, 5, ALL_METHODS),
    "cmp_hgb":       ("v2",   "percity", "hgb",  False, 5, ALL_METHODS),
    "cmp_lr":        ("v2",   "percity", "lr",   False, 5, ALL_METHODS),
    # Improvements on the winner (LightGBM, v2 + neighbours)
    "tr_new":        ("v2",   "percity", "lgbm", False, 5, ("blend", "blend_em", "blend_tp", "blend_st", "st_only")),
    "w_boundary":    ("v2",   "percity", "lgbm", False, 5, ("blend", "blend_st")),
    "w_coverage":    ("v2",   "percity", "lgbm", False, 5, ("blend", "blend_st")),
    "tr_sm":         ("v2",   "percity", "lgbm", False, 5, ("blend", "blend_sm3", "blend_sm", "blend_sm9", "blend_st_sm")),
}

# Extra learning weights for the Madrid model (see bac.training_weights)
WEIGHTING = {"w_boundary": "boundary", "w_coverage": "coverage"}

# Early development tests are logged in runs/development/; everything else in the model's folder
DEVELOPMENT = {"baseline", "percity", "base_methods", "v2_rf", "v2_hgb", "v2_lgbm", "v2_lgbm_cov", "v2_lgbm_joint"}

EXPLAIN = {
    "baseline":      "Organisers' Notebook 3+4: 60 features, Madrid scaler, Random Forest, prototype transfer",
    "percity":       "Same, but each city standardised on its own pixels",
    "base_methods":  "Same as percity, comparing all transfer methods",
    "v2_rf":         "New features (year-normalised, robust, change-point) + Random Forest",
    "v2_hgb":        "New features + sklearn gradient boosting",
    "v2_lgbm":       "New features + LightGBM (falls back to sklearn boosting if not installed)",
    "v2_lgbm_cov":   "v2_lgbm + building coverage as a feature",
    "v2_lgbm_nbr":   "v2_lgbm + neighbourhood features (5x5 window)",
    "v2_lgbm_joint": "v2_lgbm, transfer by retraining on Madrid + Amsterdam samples (slow)",
    "cmp_xgb":       "Model comparison: winner's inputs (v2 + neighbours) with XGBoost",
    "cmp_rf":        "Model comparison: winner's inputs (v2 + neighbours) with Random Forest",
    "cmp_et":        "Model comparison: winner's inputs (v2 + neighbours) with Extra Trees",
    "cmp_hgb":       "Model comparison: winner's inputs (v2 + neighbours) with sklearn boosting",
    "cmp_lr":        "Model comparison: winner's inputs (v2 + neighbours) with logistic regression",
    "tr_new":        "Winner + new Amsterdam methods: class-mix correction (blend_em), refined prototypes "
                     "(blend_tp), self-training (blend_st, st_only). Use with --skip-cv (Madrid side unchanged)",
    "w_boundary":    "Winner, but squares within 3 years of a class boundary count less while learning",
    "w_coverage":    "Winner, but squares mostly covered by buildings count more while learning",
    "tr_sm":         "Winner + spatial smoothing of the Amsterdam predictions (3x3/5x5/9x9 windows, "
                     "incl. blend_st_sm). Uses neighbours' predictions + the allowed support labels "
                     "only. Use with --skip-cv (Madrid side unchanged)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline")
    ap.add_argument("--data", default="data", help="folder with the two parquet files")
    ap.add_argument("--smoke", action="store_true", help="quick test on a small sample")
    ap.add_argument("--clean", action="store_true", help="extra cleaning (drop zeros and values >= 30,000)")
    ap.add_argument("--draws", type=int, default=20, help="random Amsterdam draws per n")
    ap.add_argument("--repeats", type=int, default=1, help="repeats of 5-fold Madrid CV")
    ap.add_argument("--no-spatial", action="store_true", help="skip spatial-block CV")
    ap.add_argument("--out", default=None, help="results CSV (default: the model's folder under runs/)")
    ap.add_argument("--model", default=None, choices=["rf", "hgb", "lgbm", "xgb", "et", "lr"],
                    help="override the experiment's model (e.g. --model hgb if LightGBM misbehaves)")
    ap.add_argument("--skip-cv", action="store_true",
                    help="skip the Madrid cross-validation (when only the transfer side changed)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for k, v in EXPLAIN.items():
            print(f"  {k:<15} {v}")
        return
    if a.exp not in EXPERIMENTS:
        raise SystemExit(f"Unknown experiment '{a.exp}'. Use --list to see the names.")

    fset, scaling, model, cov, nbr, methods = EXPERIMENTS[a.exp]
    if a.model:
        model = a.model
    if model == "lgbm" and not bac.HAS_LGBM:
        print("NOTE: lightgbm is not installed -> using sklearn gradient boosting ('hgb') instead.")
        model = "hgb"
    shots, draws, folds = bac.SHOTS, a.draws, 5
    if a.smoke:
        shots, draws, folds = [5, 25, 50], 2, 3
    if a.out is None:
        folder = (_os.path.join("runs", "development") if (a.exp in DEVELOPMENT and not a.model)
                  else bac.run_dir(model))
        if a.smoke:
            folder = _os.path.join(folder, "smoke")
        a.out = _os.path.join(folder, "results", "experiments.csv")
    name = (a.exp + (f"_{a.model}" if a.model else "") + ("_clean" if a.clean else "")
            + ("_SMOKE" if a.smoke else ""))

    t0 = time.time()
    print(f"=== {name}: {EXPLAIN[a.exp]}")
    print(f"    features={fset} scaling={scaling} model={model} coverage={cov} neighbours={nbr} "
          f"methods={methods} | CPU threads={bac.N_JOBS}\n    results -> {a.out}", flush=True)

    dm = bac.load_city_cached(f"{a.data}/madrid_train.parquet", a.clean)
    da = bac.load_city_cached(f"{a.data}/amsterdam_data.parquet", a.clean)
    if a.smoke:
        dm, da = bac.subsample(dm, 3000), bac.subsample(da, 2000)
        print(f"    SMOKE TEST: {len(dm['y'])} Madrid / {len(da['y'])} Amsterdam pixels, "
              f"{folds}-fold CV, {draws} draws, n in {shots}")
    print(f"[{bac._t()}] data ready ({time.time() - t0:.0f}s, peak memory {bac.peak_memory_gb():.1f} GB)")

    weighting = WEIGHTING.get(a.exp)
    extra_w = bac.training_weights(dm, dm["y"], weighting) if weighting else None
    if weighting:
        print(f"    learning weights: {weighting}")
    Xm, names, _ = bac.build_features(dm, fset, None, cov, nbr)
    Xa, _, _ = bac.build_features(da, fset, None, cov, nbr)
    Xm, Xa, _, _ = bac.scale_pair(Xm, Xa, scaling)
    print(f"[{bac._t()}] features: {Xm.shape[1]} per pixel ({time.time() - t0:.0f}s)")

    if a.skip_cv:
        print(f"[{bac._t()}] Madrid cross-validation SKIPPED (--skip-cv)")
        cv = dict(random_mean=np.nan, random_std=np.nan, spatial_mean=np.nan, spatial_std=np.nan,
                  confusion=np.full((4, 4), np.nan))
    else:
        print(f"[{bac._t()}] Madrid cross-validation ...", flush=True)
        cv = bac.madrid_cv(Xm, dm["y"], dm["px"], dm["py"], model, folds=folds,
                           repeats=a.repeats, spatial=not a.no_spatial, extra_w=extra_w)

    print(f"[{bac._t()}] training on all Madrid, then Amsterdam transfer ...")
    M = bac.fit_model(model, Xm, dm["y"], bac.SEED,
                      None if extra_w is None else bac.balanced_weights(dm["y"]) * extra_w)
    tr, zero = bac.transfer_eval(Xa, da["y"], M, methods=methods, shots=shots, draws=draws,
                                 Xm=Xm, ym=dm["y"], model_name=model,
                                 joint_draws=min(draws, 5), px=da["px"], py=da["py"])

    bac.log_results(a.out, name, cv, tr, zero,
                    notes=f"{fset}|{scaling}|{model}|cov={cov}|nbr={nbr}|clean={a.clean}|w={weighting}")
    print("\nConfusion matrix (rows = true class 1-4, columns = predicted; each row sums to 1):")
    print(np.round(cv["confusion"], 2))
    print(f"\n=== RESULT {name}  (total {time.time() - t0:.0f}s, peak memory {bac.peak_memory_gb():.1f} GB)")
    print(f"Madrid macro F1: random CV {cv['random_mean']:.4f} +/- {cv['random_std']:.4f}"
          + ("" if a.no_spatial or a.skip_cv else f" | spatial CV {cv['spatial_mean']:.4f} +/- {cv['spatial_std']:.4f}"))
    print(f"Amsterdam zero-shot: {zero:.4f}")
    print("Amsterdam macro F1 (mean +/- std over draws):")
    print("  method   " + "".join(f"{'n=' + str(n):>17}" for n in shots) + "      average")
    for m in methods:
        means = [np.mean(tr[m][n]) for n in shots]
        print(f"  {m:<8} " + "".join(f"{np.mean(tr[m][n]):>9.4f}+/-{np.std(tr[m][n]):.3f}" for n in shots)
              + f"   {np.mean(means):.4f}")
    print(f"\nAppended to {a.out}")


if __name__ == "__main__":
    main()
