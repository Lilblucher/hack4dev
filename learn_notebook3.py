"""
Learning companion for Notebook 3 (Preprocessing & Feature Engineering).

Goal: turn raw pixel-year rows into ONE feature vector per pixel that a
machine-learning model can learn from.

Big idea: a pixel observed for 40 years has 40 rows. If we feed those
straight to a model it treats each year as a separate example — leaking
the time pattern. Instead we SQUASH each pixel's whole time series into a
single row of summary numbers (mean/std per band, early-vs-late period
stats, year-on-year change stats, etc.). That squashed row IS the "feature
vector" the model will train on.

Run with:
    /home/clive/anaconda3/bin/python learn_notebook3.py
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Reuse the fake-data generator from notebook 2's companion script.
from learn_notebook2 import (
    make_fake_city, assign_age_class, make_flat_view,
    BASE_BANDS, CLASS_LABELS,
)

INDEX_COLS   = ['NDVI', 'NDBI', 'UI', 'MNDWI', 'BSI']
PID          = ['px_key', 'py_key']           # how we identify one pixel
EARLY_CUTOFF = 2003
LATE_START   = 2004


# -----------------------------------------------------------------------------
# STEP 1 — Fake data, label, flatten (same as notebook 2)
# -----------------------------------------------------------------------------
print("STEP 1: generate + flatten")
df_madrid    = assign_age_class(make_fake_city('Madrid',    n_pixels=200, seed=1))
df_amsterdam = assign_age_class(make_fake_city('Amsterdam', n_pixels=200, seed=2))

flat_madrid    = make_flat_view(df_madrid)
flat_amsterdam = make_flat_view(df_amsterdam)
print(f"  Madrid flat rows:    {len(flat_madrid):,}")
print(f"  Amsterdam flat rows: {len(flat_amsterdam):,}")


# -----------------------------------------------------------------------------
# STEP 2 — Fill gaps so every pixel has one row per year
# -----------------------------------------------------------------------------
# Some pixel-years are missing (clouds, bad scenes). We expand to a full
# grid (every pixel x every year) and interpolate the missing values.
# After this: zero NaNs, so later statistics are always defined.
def fill_time_series_gaps(flat):
    all_years = range(flat['year'].min(), flat['year'].max() + 1)
    pixels = flat[PID + ['city', 'weighted_mean_year', 'age_class']].drop_duplicates(PID)

    # Cartesian product: every pixel x every year
    grid = pixels.assign(_k=1).merge(
        pd.DataFrame({'year': list(all_years), '_k': 1}), on='_k'
    ).drop('_k', axis=1)

    merged = grid.merge(flat[PID + ['year'] + BASE_BANDS],
                        on=PID + ['year'], how='left')
    merged = merged.sort_values(PID + ['year'])

    # Linear interpolation inside each pixel's own time series
    for band in BASE_BANDS:
        merged[band] = (merged.groupby(PID)[band]
                              .transform(lambda s: s.interpolate().bfill().ffill()))
    return merged

print("\nSTEP 2: fill time-series gaps")
flat_madrid    = fill_time_series_gaps(flat_madrid)
flat_amsterdam = fill_time_series_gaps(flat_amsterdam)
print(f"  Madrid after gap-fill:    {len(flat_madrid):,} rows")


# -----------------------------------------------------------------------------
# STEP 3 — Spectral indices
# -----------------------------------------------------------------------------
# Raw bands depend on sunlight that day. Band RATIOS cancel that out and
# highlight physical properties (vegetation, built-up land, water...).
# NDVI = how green it is. NDBI = how built-up it is. Etc.
def compute_spectral_indices(df):
    df = df.copy()
    B, G, R = df['Blue'], df['Green'], df['Red']
    N, S1, S2 = df['NIR'], df['SWIR1'], df['SWIR2']
    eps = 1e-6
    df['NDVI']  = (N - R)  / (N + R  + eps)   # vegetation
    df['NDBI']  = (S1 - N) / (S1 + N + eps)   # built-up intensity
    df['UI']    = (S2 - N) / (S2 + N + eps)   # urban
    df['MNDWI'] = (G - S1) / (G + S1 + eps)   # water
    df['BSI']   = ((S1 + R) - (N + B)) / ((S1 + R) + (N + B) + eps)  # bare soil
    return df

print("\nSTEP 3: compute 5 spectral indices")
flat_madrid    = compute_spectral_indices(flat_madrid)
flat_amsterdam = compute_spectral_indices(flat_amsterdam)


# -----------------------------------------------------------------------------
# STEP 4 — THE MAIN EVENT: build one feature vector per pixel
# -----------------------------------------------------------------------------
# For each pixel we compute lots of summary stats over its 40-year series:
#   - overall mean + std for each band + each index
#   - early-period (1984-2003) mean + std
#   - late-period (2004+) mean + std
#   - year-on-year change mean + std (how volatile the pixel is)
# Result: one row per pixel, ~55 columns of numbers. That's a feature vector.
def build_pixel_features(flat):
    s = flat[flat['age_class'].notna()].sort_values(PID + ['year'])
    grp = s.groupby(PID + ['age_class'])

    overall = pd.concat([
        grp[BASE_BANDS + INDEX_COLS].mean().add_suffix('_mean'),
        grp[BASE_BANDS + INDEX_COLS].std().add_suffix('_std'),
    ], axis=1).reset_index()

    early = s[s['year'] <= EARLY_CUTOFF].groupby(PID)[BASE_BANDS].agg(['mean', 'std'])
    early.columns = [f'{b}_early_{stat}' for b, stat in early.columns]
    early = early.reset_index()

    late = s[s['year'] >= LATE_START].groupby(PID)[BASE_BANDS].agg(['mean', 'std'])
    late.columns = [f'{b}_late_{stat}' for b, stat in late.columns]
    late = late.reset_index()

    # Year-on-year change: how much the pixel wiggled from one year to the next.
    # A big construction event shows up as a spike in YOY variation.
    yoy = (s.sort_values(PID + ['year'])
             .groupby(PID)[BASE_BANDS].diff().abs())
    yoy[PID] = s[PID].values
    yoy_stats = yoy.groupby(PID).agg(['mean', 'std'])
    yoy_stats.columns = [f'{b}_yoy_{stat}' for b, stat in yoy_stats.columns]
    yoy_stats = yoy_stats.reset_index()

    out = overall.merge(early, on=PID).merge(late, on=PID).merge(yoy_stats, on=PID)
    return out

print("\nSTEP 4: build per-pixel feature vectors")
features_madrid    = build_pixel_features(flat_madrid)
features_amsterdam = build_pixel_features(flat_amsterdam)

print(f"  Madrid:    {features_madrid.shape[0]} pixels x {features_madrid.shape[1]} cols")
print(f"  Amsterdam: {features_amsterdam.shape[0]} pixels x {features_amsterdam.shape[1]} cols")

print("\n  Example columns:", list(features_madrid.columns[:8]), "...")


# -----------------------------------------------------------------------------
# STEP 5 — Pack into X (features) and y (labels)
# -----------------------------------------------------------------------------
# X_madrid.shape = (n_pixels, n_features)   <- the model's input
# y_madrid.shape = (n_pixels,)              <- the correct answer (1-4)
FEATURE_COLS = [c for c in features_madrid.columns if c not in PID + ['age_class']]

X_madrid = features_madrid[FEATURE_COLS].values.astype(np.float64)
y_madrid = features_madrid['age_class'].values.astype(int)
X_amst   = features_amsterdam[FEATURE_COLS].values.astype(np.float64)
y_amst   = features_amsterdam['age_class'].values.astype(int)

# Any NaNs? Shouldn't be any after gap-fill, but check.
X_madrid = np.nan_to_num(X_madrid, nan=0.0)
X_amst   = np.nan_to_num(X_amst,   nan=0.0)

print(f"\nSTEP 5: pack into X, y")
print(f"  X_madrid: {X_madrid.shape}, y_madrid: {y_madrid.shape}")
print(f"  X_amst:   {X_amst.shape},   y_amst:   {y_amst.shape}")


# -----------------------------------------------------------------------------
# STEP 6 — Standardise (zero mean, unit variance)
# -----------------------------------------------------------------------------
# Different features live on different scales (Blue ~2000, NDVI ~0.3). Some
# ML models care about scale (k-NN, SVM, neural nets); some don't (Random
# Forest). StandardScaler = subtract mean, divide by std.
# IMPORTANT: fit on Madrid ONLY, then apply to Amsterdam. That mirrors the
# real-world transfer scenario — you don't peek at Amsterdam while training.
scaler = StandardScaler()
X_madrid = scaler.fit_transform(X_madrid)
X_amst   = scaler.transform(X_amst)
print("\nSTEP 6: standardised (fit on Madrid, applied to Amsterdam)")


# -----------------------------------------------------------------------------
# STEP 7 — Save for notebook 4
# -----------------------------------------------------------------------------
import pickle
from pathlib import Path
out = Path(__file__).parent / 'preprocessed_fake.pkl'
with open(out, 'wb') as f:
    pickle.dump({
        'X_madrid': X_madrid, 'y_madrid': y_madrid,
        'X_amst':   X_amst,   'y_amst':   y_amst,
        'feature_names': FEATURE_COLS,
        'scaler': scaler,
    }, f)
print(f"\nSTEP 7: saved -> {out}")

print("\nDone. You now have:")
print("  * X_madrid  = features (numbers the model will look at)")
print("  * y_madrid  = labels (1,2,3,4 — what we want it to predict)")
print("  * Same for Amsterdam.")
print("\nNext: notebook 4 trains a model on (X_madrid, y_madrid) and checks")
print("how well it predicts y_amst from X_amst.")
