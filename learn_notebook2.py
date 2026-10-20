"""
Learning companion for Notebook 2 (Reading & Understanding the Data).

We fake the Madrid/Amsterdam parquet files so you can see every step run.
The *shape* of the fake data matches the real hackathon data: same column
names, same 6 Landsat bands, same wide-format with up to 3 observations
per pixel-year, same QA flags.

Run it with:
    /home/clive/anaconda3/bin/python learn_notebook2.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. CONSTANTS — same as the real notebook
# -----------------------------------------------------------------------------
BASE_BANDS   = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
CLASS_EVENTS = {'Amsterdam': 1945, 'Madrid': 1960}   # class 1/2 boundary year
CLASS_COLORS = {1: '#4393c3', 2: '#2ca25f', 3: '#fd8d3c', 4: '#de2d26'}
CLASS_LABELS = {
    'Amsterdam': {1: 'Pre-1945', 2: '1945-1984', 3: '1984-2004', 4: '2004-2024'},
    'Madrid':    {1: 'Pre-1960', 2: '1960-1984', 3: '1984-2004', 4: '2004-2024'},
}


# -----------------------------------------------------------------------------
# 2. FAKE DATA GENERATOR
# -----------------------------------------------------------------------------
# Each row = one pixel in one year. We pretend each class has a slightly
# different spectral signature (older buildings reflect differently than new
# concrete). That lets a model actually learn something from the fake data.
def make_fake_city(city, n_pixels=400, seed=0):
    rng = np.random.default_rng(seed)

    # 1. Pick a random "true" construction year for each pixel.
    #    We skew toward older buildings on purpose, like real cities.
    years_built = rng.choice(
        np.arange(1870, 2024),
        size=n_pixels,
        p=np.linspace(2, 1, 2024 - 1870) / np.linspace(2, 1, 2024 - 1870).sum(),
    )

    # Each class has a different "centre" for each band — this is what the
    # model will eventually learn to pick up on.
    event = CLASS_EVENTS[city]
    def band_centres(year):
        if year < event:       return [1800, 2000, 2300, 2600, 2200, 1800]  # class 1
        elif year < 1984:      return [2000, 2200, 2500, 2900, 2500, 2100]  # class 2
        elif year < 2004:      return [2300, 2500, 2800, 3200, 2800, 2400]  # class 3
        else:                  return [2600, 2800, 3100, 3500, 3100, 2700]  # class 4

    rows = []
    for pix_id, built in enumerate(years_built):
        px_key = rng.integers(0, 1000)
        py_key = rng.integers(0, 1000)
        # Each pixel has observations in multiple years (1984-2024).
        for yr in range(1984, 2025):
            centres = band_centres(built)
            row = {
                'pixel_id': f'{city}_{px_key}_{py_key}_{yr}',
                'city': city,
                'year': yr,
                'px_key': px_key, 'py_key': py_key,
                'coverage': rng.uniform(0.15, 0.95),
                'weighted_mean_year': built,
            }
            # Up to 3 observations ("slots") per year. Add noise around centres.
            for slot in [1, 2, 3]:
                valid = rng.random() > 0.3                  # 70% of slots valid
                for b, c in zip(BASE_BANDS, centres):
                    noise = rng.normal(0, 150)
                    row[f'{b}_{slot}'] = c + noise if valid else np.nan
                row[f'qa_valid_{slot}'] = valid
            rows.append(row)
    return pd.DataFrame(rows)


print("Generating fake Madrid + Amsterdam data...")
df_madrid = make_fake_city('Madrid',    n_pixels=300, seed=1)
df_amst   = make_fake_city('Amsterdam', n_pixels=300, seed=2)
print(f"  Madrid rows:    {len(df_madrid):,}")
print(f"  Amsterdam rows: {len(df_amst):,}")


# -----------------------------------------------------------------------------
# 3. ASSIGN AGE CLASSES — exact same function the real notebook uses
# -----------------------------------------------------------------------------
# `weighted_mean_year` is a number (e.g. 1973). pd.cut() buckets it into 1-4
# using the city-specific boundaries.
def assign_age_class(data, events=CLASS_EVENTS):
    out = data.copy()
    out['age_class'] = pd.NA
    for city, ev in events.items():
        mask = out['city'] == city
        if mask.any():
            bins = [-np.inf, ev, 1984, 2004, np.inf]
            out.loc[mask, 'age_class'] = pd.cut(
                out.loc[mask, 'weighted_mean_year'],
                bins=bins, labels=[1, 2, 3, 4]
            ).astype('Int64')
    return out


df_madrid = assign_age_class(df_madrid)
df_amst   = assign_age_class(df_amst)

print("\nAge class counts (Madrid rows):")
print(df_madrid['age_class'].value_counts().sort_index().to_string())


# -----------------------------------------------------------------------------
# 4. WIDE -> FLAT (pick the first valid observation per pixel-year)
# -----------------------------------------------------------------------------
# The real data has Blue_1, Blue_2, Blue_3. We want ONE Blue per row.
# Rule: take slot 1 if it's valid, else slot 2, else slot 3.
BLUE_MAX = 15_000  # kick out atmospheric outliers (real-data gotcha)

def get_best_obs_band(data, band):
    col = np.full(len(data), np.nan)
    for slot in [1, 2, 3]:
        bc, qc = f'{band}_{slot}', f'qa_valid_{slot}'
        valid = data[qc].fillna(False).values
        # only fill in cells that are still nan AND whose slot is valid
        col = np.where(np.isnan(col) & valid, data[bc].values, col)
    return col

def make_flat_view(data):
    keep = ['pixel_id', 'city', 'year', 'px_key', 'py_key',
            'weighted_mean_year', 'age_class']
    out = data[keep].copy()
    for band in BASE_BANDS:
        out[band] = get_best_obs_band(data, band)
    out = out.dropna(subset=BASE_BANDS)                 # need all 6 bands
    out = out[out['Blue'] <= BLUE_MAX].copy()           # drop outliers
    return out


df_madrid_flat = make_flat_view(df_madrid)
df_amst_flat   = make_flat_view(df_amst)
print(f"\nFlat Madrid: {len(df_madrid_flat):,} rows (one obs per pixel-year)")
print(df_madrid_flat.head())


# -----------------------------------------------------------------------------
# 5. PLOT — class distribution + a sample time series
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

for ax, (name, flat) in zip(axes, [('Madrid', df_madrid_flat),
                                   ('Amsterdam', df_amst_flat)]):
    locs   = flat.drop_duplicates(subset=['px_key', 'py_key'])
    counts = locs['age_class'].value_counts().sort_index()
    labels = CLASS_LABELS[name]
    colors = [CLASS_COLORS[int(c)] for c in counts.index]
    xlabs  = [f'Class {int(c)}\n{labels[int(c)]}' for c in counts.index]
    ax.bar(xlabs, counts.values, color=colors, edgecolor='black')
    ax.set_title(f'{name} — pixels per class')
    ax.set_ylabel('Unique pixel locations')

plt.tight_layout()
plt.savefig('/tmp/class_distribution.png', dpi=100)
print("\nSaved: /tmp/class_distribution.png")


# One-pixel time series — do newer buildings really look different?
fig, ax = plt.subplots(figsize=(10, 5))
for cls in [1, 2, 3, 4]:
    sample = df_madrid_flat[df_madrid_flat['age_class'] == cls]
    if sample.empty: continue
    one_pixel = sample.iloc[0][['px_key', 'py_key']]
    ts = df_madrid_flat[
        (df_madrid_flat['px_key'] == one_pixel['px_key']) &
        (df_madrid_flat['py_key'] == one_pixel['py_key'])
    ].sort_values('year')
    ax.plot(ts['year'], ts['NIR'], 'o-',
            color=CLASS_COLORS[cls],
            label=f'Class {cls} ({CLASS_LABELS["Madrid"][cls]})')
ax.set_xlabel('Year')
ax.set_ylabel('NIR reflectance')
ax.set_title('One pixel per class — NIR over time (Madrid)')
ax.legend()
plt.tight_layout()
plt.savefig('/tmp/time_series.png', dpi=100)
print("Saved: /tmp/time_series.png")

print("\nDone. Open the two PNGs to see the plots.")
