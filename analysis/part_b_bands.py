"""
Part B.4-B.6: band-level analyses needing the flat view (read-only, memory-careful).
Flat view: first slot whose qa_valid_N is True; drop any-band-missing; drop Blue>15000.
Processes one city at a time and frees memory between them.
"""
import os, gc
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = HERE
BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
E = {"Madrid": 1960, "Amsterdam": 1945}
FILES = {"Madrid": "madrid_train.parquet", "Amsterdam": "amsterdam_data.parquet"}

def assign_class(wmy, city):
    e = E[city]
    return pd.cut(wmy, bins=[-np.inf, e, 1984, 2004, np.inf], labels=[1, 2, 3, 4]).astype("Int64")

def flat_view(city):
    cols = (["px_key", "py_key", "year", "weighted_mean_year"]
            + [f"{b}_{s}" for s in (1, 2, 3) for b in BANDS]
            + [f"qa_valid_{s}" for s in (1, 2, 3)]
            + [f"scene_id_{s}" for s in (1, 2, 3)])
    df = pd.read_parquet(os.path.join(ROOT, FILES[city]), columns=cols)
    n0 = len(df)
    v1, v2, v3 = df["qa_valid_1"].to_numpy(), df["qa_valid_2"].to_numpy(), df["qa_valid_3"].to_numpy()
    slot = np.where(v1, 1, np.where(v2, 2, np.where(v3, 3, 0)))  # 0 = no valid slot
    keep = slot > 0
    out = {"px_key": df["px_key"].to_numpy(), "py_key": df["py_key"].to_numpy(),
           "year": df["year"].to_numpy(), "wmy": df["weighted_mean_year"].to_numpy(),
           "slot": slot}
    for b in BANDS:
        arr = np.select([slot == 1, slot == 2, slot == 3],
                        [df[f"{b}_1"].to_numpy(), df[f"{b}_2"].to_numpy(), df[f"{b}_3"].to_numpy()],
                        default=np.nan).astype("float32")
        out[b] = arr
    sid = np.select([slot == 1, slot == 2, slot == 3],
                    [df["scene_id_1"].to_numpy(), df["scene_id_2"].to_numpy(), df["scene_id_3"].to_numpy()],
                    default="")
    out["scene_id"] = sid
    out["n_valid"] = v1.astype(int) + v2.astype(int) + v3.astype(int)
    fv = pd.DataFrame(out)
    del df; gc.collect()
    fv = fv[keep].copy()
    n_valid_slot = len(fv)
    # drop any-band-missing
    fv = fv.dropna(subset=BANDS)
    n_after_missing = len(fv)
    # drop Blue > 15000
    blue_hi = int((fv["Blue"] > 15000).sum())
    fv = fv[fv["Blue"] <= 15000].copy()
    fv["cls"] = assign_class(fv["wmy"], city)
    print(f"  rows raw={n0}  with-valid-slot={n_valid_slot}  "
          f"after-missing={n_after_missing}  Blue>15k removed={blue_hi}  -> flat rows={len(fv)}")
    return fv

for city in ["Madrid", "Amsterdam"]:
    print("\n" + "=" * 70); print(city); print("=" * 70)
    fv = flat_view(city)

    # ---- B.4 city shift: per-year per-band medians, before vs after ------
    yb = fv.groupby("year")[BANDS].median()        # per-year median, this city
    before_level = yb.mean()                        # avg of yearly medians per band
    # after subtracting this city's own per-year median:
    resid = fv[BANDS].to_numpy() - yb.loc[fv["year"]].to_numpy()
    after_yb = pd.DataFrame(resid, columns=BANDS)
    after_yb["year"] = fv["year"].to_numpy()
    after_level = after_yb.groupby("year")[BANDS].median().mean()
    globals().setdefault("_shift", {})["_shift_%s_before" % city] = before_level
    globals()["_shift"]["_shift_%s_after" % city] = after_level
    print("\n[B.4] mean of per-year band medians (BEFORE normalisation):")
    print(before_level.round(1).to_string())
    print("      after subtracting each city's own per-year median, the per-year")
    print("      median is centred at ~0 by construction:")
    print(after_level.round(3).to_string())
    yb.to_csv(os.path.join(OUT, f"b4_yearly_band_medians_{city.lower()}.csv"))

    # ---- B.5 remaining outliers -----------------------------------------
    hi = fv[(fv[BANDS] >= 30000).any(axis=1)]
    zero = fv[(fv[BANDS] == 0).any(axis=1)]
    print(f"\n[B.5] flat-view rows with any band >= 30000: {len(hi)}; any band == 0: {len(zero)}")
    if len(hi):
        print("      >=30000 by year:", hi["year"].value_counts().sort_index().to_dict())
        print("      >=30000 top scenes:", hi["scene_id"].value_counts().head(3).to_dict())
    if len(zero):
        print("      ==0 by year:", zero["year"].value_counts().sort_index().to_dict())

    # ---- B.6 observation density per pixel per period -------------------
    fv["period"] = np.where(fv["year"] <= 2003, "early(1984-2003)", "late(2004+)")
    # valid scenes contributed per pixel in each period, then mean over pixels per class
    per_px = fv.groupby(["cls", "period", "px_key", "py_key"], observed=True)["n_valid"].sum()
    dens = per_px.groupby(["cls", "period"], observed=True).mean().unstack()
    print("\n[B.6] mean valid Landsat scenes per pixel, per period, by class:")
    print(dens.round(1).to_string())
    dens.round(2).to_csv(os.path.join(OUT, f"b6_obs_density_{city.lower()}.csv"))

    del fv, per_px; gc.collect()

# cross-city gap summary for B.4
print("\n[B.4 summary] Madrid-minus-Amsterdam band level gap (BEFORE vs AFTER normalisation):")
sh = globals()["_shift"]
gap_before = (sh["_shift_Madrid_before"] - sh["_shift_Amsterdam_before"]).round(1)
gap_after = (sh["_shift_Madrid_after"] - sh["_shift_Amsterdam_after"]).round(3)
print("  before:", gap_before.to_dict())
print("  after :", gap_after.to_dict())
print("\nPart B (bands) done.")
