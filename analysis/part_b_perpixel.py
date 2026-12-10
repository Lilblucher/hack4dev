"""
Part B.1-B.3: per-pixel analyses (light columns, read-only).
Pixel identity is (px_key, py_key)  NOTE: pixel_id is unique per ROW, not per pixel.
Outputs: tables printed + PNGs/CSVs into analysis/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = HERE
E = {"Madrid": 1960, "Amsterdam": 1945}
FILES = {"Madrid": "madrid_train.parquet", "Amsterdam": "amsterdam_data.parquet"}

def assign_class(wmy, city):
    e = E[city]
    return pd.cut(wmy, bins=[-np.inf, e, 1984, 2004, np.inf], labels=[1, 2, 3, 4]).astype("Int64")

def pixels(city):
    """One row per real pixel with class, coverage, grid keys."""
    df = pd.read_parquet(os.path.join(ROOT, FILES[city]),
                         columns=["px_key", "py_key", "coverage", "weighted_mean_year"])
    df = df.drop_duplicates(["px_key", "py_key"]).reset_index(drop=True)
    df["cls"] = assign_class(df["weighted_mean_year"], city)
    return df

for city in ["Madrid", "Amsterdam"]:
    print("\n" + "=" * 70)
    print(city, " (E =", E[city], ")")
    print("=" * 70)
    px = pixels(city)
    print(f"pixels: {len(px)}")
    print("pixels per class:", px["cls"].value_counts().sort_index().to_dict())

    # ---- B.1 boundary label noise ---------------------------------------
    wmy = px["weighted_mean_year"].to_numpy()
    bounds = {"E": E[city], "1984": 1984, "2004": 2004}
    print("\n[B.1] pixels whose weighted_mean_year sits within +/- k years of a class boundary:")
    rowsb = []
    for name, b in bounds.items():
        for k in (1, 3, 5):
            cnt = int((np.abs(wmy - b) <= k).sum())
            rowsb.append((name, b, k, cnt, round(100 * cnt / len(px), 2)))
    b1 = pd.DataFrame(rowsb, columns=["boundary", "year", "within_k", "pixels", "pct_of_city"])
    print(b1.to_string(index=False))
    # total near ANY boundary
    for k in (1, 3, 5):
        near = np.zeros(len(px), bool)
        for b in bounds.values():
            near |= np.abs(wmy - b) <= k
        print(f"      near ANY boundary within +/-{k}: {int(near.sum())} "
              f"({100*near.mean():.1f}% of pixels)")
    b1.to_csv(os.path.join(OUT, f"b1_boundary_noise_{city.lower()}.csv"), index=False)

    # ---- B.2 coverage vs class ------------------------------------------
    print("\n[B.2] coverage distribution by class (fraction of pixel covered by buildings):")
    cov = px.groupby("cls", observed=True)["coverage"].describe()[["mean", "25%", "50%", "75%"]]
    print(cov.round(3).to_string())
    # label-noise proxy: are low-coverage pixels closer to a boundary?
    nearest = np.min([np.abs(wmy - b) for b in bounds.values()], axis=0)
    px["dist_to_boundary"] = nearest
    px["cov_bin"] = pd.cut(px["coverage"], [0.15, 0.3, 0.5, 0.7, 1.01],
                           labels=["0.15-0.3", "0.3-0.5", "0.5-0.7", "0.7-1.0"])
    prox = px.groupby("cov_bin", observed=True).agg(
        n=("dist_to_boundary", "size"),
        median_dist_to_boundary=("dist_to_boundary", "median"),
        pct_within_5y=("dist_to_boundary", lambda s: 100 * (s <= 5).mean()))
    print("      label-noise proxy  (lower dist / higher %within5y = noisier labels):")
    print(prox.round(2).to_string())

    # ---- B.3 spatial layout --------------------------------------------
    # spatial autocorrelation: fraction of adjacent pixel pairs sharing a class
    cls_map = {(r.px_key, r.py_key): r.cls for r in px.itertuples()}
    same = tot = 0
    for (x, y), c in cls_map.items():
        if pd.isna(c):
            continue
        for nb in [(x + 1, y), (x, y + 1)]:
            cn = cls_map.get(nb)
            if cn is not None and not pd.isna(cn):
                tot += 1
                same += (c == cn)
    vc = px["cls"].value_counts(normalize=True)
    expected = float((vc ** 2).sum())   # P(two random pixels share class)
    print(f"\n[B.3] adjacent pixels sharing the same class: {same}/{tot} = {same/tot:.1%}"
          f"   (random baseline {expected:.1%})")
    print(f"      -> classes are spatially clustered by a factor of {(same/tot)/expected:.2f}x")

    # scatter plot coloured by class
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = {1: "#2c3e50", 2: "#2980b9", 3: "#27ae60", 4: "#e67e22"}
    for c in [1, 2, 3, 4]:
        s = px[px["cls"] == c]
        ax.scatter(s["px_key"], s["py_key"], s=2, c=colors[c], label=f"Class {c}", alpha=0.6)
    ax.set_title(f"{city}: building-age class by grid position")
    ax.set_xlabel("px_key (west->east)"); ax.set_ylabel("py_key (south->north)")
    ax.legend(markerscale=4, loc="best"); ax.set_aspect("equal")
    fig.tight_layout()
    p = os.path.join(OUT, f"b3_spatial_{city.lower()}.png")
    fig.savefig(p, dpi=110); plt.close(fig)
    print(f"      saved {os.path.basename(p)}")
    del px

print("\nPart B (per-pixel) done.")
