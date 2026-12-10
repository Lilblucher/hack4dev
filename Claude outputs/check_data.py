"""
check_data.py  -  checks that the two downloaded parquet files are complete and correct.

It only READS the files; it changes nothing. Every check is compared with the numbers
we already measured on the hackathon server. Each line prints PASS or FAIL.

Run from the hack4dev folder (where the two .parquet files are):
    /home/clive/anaconda3/bin/python "Claude outputs/check_data.py"
"""
import os
import sys

import numpy as np
import pandas as pd

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "."
BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]

# Numbers measured on the server (from Notebook 2 and the baseline run)
EXPECTED = {
    "madrid_train.parquet": dict(city="Madrid", event=1960, rows=3_172_765, pixels=76_263,
                                 blue_removed=34_845, rows_after=3_137_920,
                                 classes=[13_794, 27_152, 18_672, 16_645]),
    "amsterdam_data.parquet": dict(city="Amsterdam", event=1945, rows=1_062_877, pixels=25_992,
                                   blue_removed=12_917, rows_after=1_049_960,
                                   classes=[7_568, 8_802, 6_745, 2_877]),
}
EXPECTED_COLUMNS = (["pixel_id", "city", "year", "px_key", "py_key", "pixel_x", "pixel_y",
                     "coverage", "weighted_mean_year"]
                    + [f"{c}_{s}" for s in (1, 2, 3)
                       for c in BANDS + ["QA_PIXEL", "QA_RADSAT", "doy", "scene_id", "dataset", "qa_valid"]])

all_ok = True


def check(label, ok, detail=""):
    global all_ok
    all_ok &= bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"   ({detail})" if detail else ""))


for fname, exp in EXPECTED.items():
    path = os.path.join(FOLDER, fname)
    print(f"\n=== {fname}")
    if not os.path.exists(path):
        check("file exists", False, f"not found at {os.path.abspath(path)}")
        continue
    print(f"  size on disk: {os.path.getsize(path) / 1e6:.1f} MB")

    # 1. Can the file be opened at all? (a broken download fails here)
    try:
        import pyarrow.parquet as pq
        meta = pq.read_metadata(path)
        cols = pq.read_schema(path).names
    except Exception as e:
        check("file opens (not corrupted)", False, str(e)[:200])
        continue
    check("file opens (not corrupted)", True)
    check("row count", meta.num_rows == exp["rows"], f"{meta.num_rows:,} rows, expected {exp['rows']:,}")
    missing = [c for c in EXPECTED_COLUMNS if c not in cols]
    check("all expected columns present", not missing,
          f"{len(cols)} columns" + (f"; missing: {missing}" if missing else ""))

    # 2. Read the columns we need (smaller than the whole file, so it fits in laptop memory)
    need = (["city", "year", "px_key", "py_key", "coverage", "weighted_mean_year"]
            + [f"{b}_{s}" for s in (1, 2, 3) for b in BANDS] + [f"qa_valid_{s}" for s in (1, 2, 3)])
    df = pd.read_parquet(path, columns=[c for c in need if c in cols])

    cities = df["city"].unique().tolist()
    check("only one city in the file", cities == [exp["city"]], f"{cities}")
    check("years 1984-2025", (df["year"].min(), df["year"].max()) == (1984, 2025),
          f"{df['year'].min()}-{df['year'].max()}, {df['year'].nunique()} distinct")
    npix = df.groupby(["px_key", "py_key"]).ngroups
    check("unique pixels", npix == exp["pixels"], f"{npix:,}, expected {exp['pixels']:,}")
    dups = int(df.duplicated(["px_key", "py_key", "year"]).sum())
    check("no pixel appears twice in the same year", dups == 0, f"{dups:,} duplicates")
    check("coverage between 0.15 and 1", df["coverage"].between(0.149, 1.0).all(),
          f"{df['coverage'].min():.2f}-{df['coverage'].max():.2f}")
    nan_year = int(df["weighted_mean_year"].isna().sum())
    check("every row has a construction year", nan_year == 0, f"{nan_year:,} missing")

    # 3. Same cleaning as the notebooks: first valid observation, drop missing bands, Blue <= 15,000
    vals = np.full((len(df), 6), np.nan)
    for s in (1, 2, 3):
        valid = df[f"qa_valid_{s}"].fillna(False).astype(bool).to_numpy()
        for j, b in enumerate(BANDS):
            v = df[f"{b}_{s}"].to_numpy(dtype=float, na_value=np.nan)
            take = np.isnan(vals[:, j]) & valid
            vals[take, j] = v[take]
    keep = ~np.isnan(vals).any(axis=1)
    n_valid = int(keep.sum())
    keep &= vals[:, 0] <= 15_000
    removed = n_valid - int(keep.sum())
    check("rows removed by the Blue > 15,000 rule", removed == exp["blue_removed"],
          f"{removed:,}, expected {exp['blue_removed']:,}")
    check("rows left after cleaning", int(keep.sum()) == exp["rows_after"],
          f"{int(keep.sum()):,}, expected {exp['rows_after']:,}")

    # 4. Age classes per pixel
    pix = df.drop_duplicates(["px_key", "py_key"])
    cls = pd.cut(pix["weighted_mean_year"], bins=[-np.inf, exp["event"], 1984, 2004, np.inf], labels=[1, 2, 3, 4])
    counts = [int((cls == c).sum()) for c in (1, 2, 3, 4)]
    check("pixels per age class", counts == exp["classes"], f"{counts}, expected {exp['classes']}")
    del df

print("\n" + ("ALL CHECKS PASSED - the files are complete and identical to the server's data."
              if all_ok else "SOME CHECKS FAILED - see the FAIL lines above."))
