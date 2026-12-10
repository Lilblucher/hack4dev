"""
bac.py  -  Building Age Classification toolkit (Hack4Dev 2026, Clive Moono)

Everything the experiments and the final submission need, in one file:

  1. load_city()        read a parquet file -> clean pixel x year "cube"
  2. build_features()   cube -> one feature row per pixel
                        'base' = the organisers' 60 features (Notebook 3)
                        'v2'   = year-normalised, robust, change-point features
  3. scale_pair()       standardise Madrid / Amsterdam features
  4. make_model()       Random Forest / HistGradientBoosting / LightGBM
  5. madrid_cv()        Madrid cross-validation (random + spatial-block)
  6. transfer_eval()    Amsterdam few-shot evaluation at n = 5..200 per class
  7. Stage1 / adapt()   the final Madrid model + the Amsterdam transfer step
  8. log_results(), summary(), plot_f1_vs_n()  - results CSV and slide figures

Words used below:
  pixel     one 30 m x 30 m square of the city
  cube      array [pixel, year, band] of reflectance values
  feature   one number describing a pixel (e.g. "median NIR over all years")
  macro F1  score 0..1, the average F1 over the 4 classes (all classes count equally)
  support   the few labelled Amsterdam pixels we are allowed to use (n per class)
  query     all the other Amsterdam pixels, which we predict and score
"""

import glob
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, GroupKFold

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
INDICES = ["NDVI", "NDBI", "UI", "MNDWI", "BSI"]
CLASS_EVENTS = {"Amsterdam": 1945, "Madrid": 1960}
CLASSES = np.array([1, 2, 3, 4])
BLUE_MAX = 15_000
SHOTS = [5, 25, 50, 100, 200]
SEED = 42

def _cpus():
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 4


# Number of CPU threads for training. Fixed (not "all cores") because the server is shared
# and LightGBM can hang when it starts too many threads. Override: %env BAC_JOBS=4
N_JOBS = int(os.environ.get("BAC_JOBS", min(8, _cpus())))

try:
    import lightgbm as lgb  # optional
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    import xgboost as xgb  # optional
    HAS_XGB = True
except Exception:
    HAS_XGB = False

MODEL_NAMES = {
    "lgbm": "LightGBM (boosting, leaf-wise trees)",
    "xgb": "XGBoost (boosting, level-wise trees)",
    "hgb": "scikit-learn HistGradientBoosting (boosting)",
    "rf": "Random Forest (independent trees that vote)",
    "et": "Extra Trees (more random independent trees)",
    "lr": "Logistic regression (straight-line boundaries, no trees)",
}


def _t():
    return time.strftime("%H:%M:%S")


# ----------------------------------------------------------------------------
# 1. Loading and cleaning
# ----------------------------------------------------------------------------
def load_city(path, extra_clean=False, verbose=True):
    """Read one city's parquet and return a dict with a pixel x year x band cube.

    Cleaning is identical to the organisers' notebooks (first QA-valid
    observation per row, drop rows with a missing band, drop Blue > 15,000).
    extra_clean=True also drops rows with a zero band or any band >= 30,000.
    """
    import pyarrow.parquet as pq

    avail = set(pq.read_schema(path).names)
    has_labels = "weighted_mean_year" in avail
    want = (["city", "year", "px_key", "py_key", "coverage", "weighted_mean_year"]
            + [f"{b}_{s}" for s in (1, 2, 3) for b in BANDS]
            + [f"qa_valid_{s}" for s in (1, 2, 3)])
    df = pd.read_parquet(path, columns=[c for c in want if c in avail])
    city = str(df["city"].iloc[0])
    n_raw = len(df)

    # first QA-valid observation per band (same rule as get_best_obs_band)
    vals = np.full((len(df), 6), np.nan, dtype=np.float32)
    for s in (1, 2, 3):
        qc = f"qa_valid_{s}"
        if qc not in df:
            continue
        valid = df[qc].fillna(False).astype(bool).to_numpy()
        for j, b in enumerate(BANDS):
            c = f"{b}_{s}"
            if c not in df:
                continue
            v = df[c].to_numpy(dtype=np.float32, na_value=np.nan)
            take = np.isnan(vals[:, j]) & valid
            vals[take, j] = v[take]

    keep = ~np.isnan(vals).any(axis=1)
    n_valid = int(keep.sum())
    keep &= np.nan_to_num(vals[:, 0], nan=np.inf) <= BLUE_MAX
    n_blue = n_valid - int(keep.sum())
    n_extra = 0
    if extra_clean:
        bad = (vals <= 0).any(axis=1) | (vals >= 30_000).any(axis=1)
        n_extra = int((keep & bad).sum())
        keep &= ~bad

    if not has_labels:
        df["weighted_mean_year"] = np.nan
    if "coverage" not in df:
        df["coverage"] = np.nan
    df = df.loc[keep, ["year", "px_key", "py_key", "coverage", "weighted_mean_year"]].reset_index(drop=True)
    vals = vals[keep]

    # pixel index
    pid, uniq = pd.factorize(pd.MultiIndex.from_arrays([df["px_key"].to_numpy(), df["py_key"].to_numpy()]))
    P = len(uniq)
    years = np.arange(int(df["year"].min()), int(df["year"].max()) + 1)
    yi = df["year"].to_numpy() - years[0]

    cube = np.full((P, len(years), 6), np.nan, dtype=np.float32)
    cube[pid, yi] = vals

    first = df.groupby(pid).first()
    px = np.array([k[0] for k in uniq], dtype=np.int64)
    py = np.array([k[1] for k in uniq], dtype=np.int64)
    wmy = first["weighted_mean_year"].to_numpy(dtype=float)
    cov = first["coverage"].to_numpy(dtype=float) if "coverage" in first else np.full(P, np.nan)

    ev = CLASS_EVENTS.get(city, 1960)
    y = pd.cut(wmy, bins=[-np.inf, ev, 1984, 2004, np.inf], labels=[1, 2, 3, 4]).astype(float)
    lab = ~np.isnan(y) if has_labels else np.ones(P, bool)
    y = np.nan_to_num(y, nan=-1)          # -1 = unknown label (test file without labels)

    out = dict(city=city, years=years, cube=cube[lab], px=px[lab], py=py[lab],
               y=y[lab].astype(int), wmy=wmy[lab], coverage=cov[lab])
    if verbose:
        counts = {c: int((out["y"] == c).sum()) for c in CLASSES}
        print(f"[{_t()}] {city}: {n_raw:,} raw rows | removed {n_blue:,} rows with Blue > {BLUE_MAX:,}"
              + (f" | extra clean removed {n_extra:,}" if extra_clean else "")
              + f"\n          {lab.sum():,} labelled pixels x {len(years)} years | classes {counts}")
    return out


def load_city_cached(path, extra_clean=False, cache_dir="cache", verbose=True):
    """Same as load_city, but saves the cleaned cube to cache/ so later runs load in seconds."""
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    cp = os.path.join(cache_dir, f"{stem}_{'extra' if extra_clean else 'std'}.npz")
    if os.path.exists(cp) and os.path.getmtime(cp) > os.path.getmtime(path):
        z = np.load(cp, allow_pickle=False)
        d = {k: z[k] for k in z.files}
        d["city"] = str(d["city"])
        if verbose:
            print(f"[{_t()}] {d['city']}: loaded from cache ({len(d['y']):,} pixels)")
        return d
    d = load_city(path, extra_clean, verbose)
    np.savez(cp, **d)
    return d


def concat_cities(d1, d2):
    """Join two pixel sets of the same city (e.g. provided data + hidden test pixels) on a
    common year axis. Used so that neighbourhood features see all known pixels."""
    years = np.arange(min(d1["years"][0], d2["years"][0]), max(d1["years"][-1], d2["years"][-1]) + 1)

    def pad(d):
        c = np.full((d["cube"].shape[0], len(years), 6), np.nan, np.float32)
        o = d["years"][0] - years[0]
        c[:, o:o + len(d["years"])] = d["cube"]
        return c
    out = {k: np.concatenate([d1[k], d2[k]]) for k in ("px", "py", "y", "wmy", "coverage")}
    out.update(cube=np.concatenate([pad(d1), pad(d2)]), years=years, city=d1["city"])
    return out


def subsample(d, n_pixels, seed=SEED):
    """Random subset of pixels (used by --smoke for a quick test run)."""
    if n_pixels >= len(d["y"]):
        return d
    idx = np.sort(np.random.default_rng(seed).choice(len(d["y"]), n_pixels, replace=False))
    per_pixel = {"cube", "px", "py", "y", "wmy", "coverage"}
    return {k: (v[idx] if k in per_pixel else v) for k, v in d.items()}


def peak_memory_gb():
    """Peak memory used by this Python process so far (Linux)."""
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


# ----------------------------------------------------------------------------
# 2. Feature engineering
# ----------------------------------------------------------------------------
def fill_gaps(a):
    """Linear interpolation along the year axis, edges filled with the nearest
    observed value (same result as the organisers' fill_time_series_gaps).
    a: [P, Y] float array with NaN for missing years."""
    a = a.astype(np.float64)
    P, Y = a.shape
    valid = ~np.isnan(a)
    idx = np.broadcast_to(np.arange(Y), (P, Y))
    prev = np.maximum.accumulate(np.where(valid, idx, -1), axis=1)
    nxt = np.minimum.accumulate(np.where(valid, idx, Y)[:, ::-1], axis=1)[:, ::-1]
    rows = np.arange(P)[:, None]
    pv = a[rows, np.clip(prev, 0, Y - 1)]
    nv = a[rows, np.clip(nxt, 0, Y - 1)]
    hp, hn = prev >= 0, nxt < Y
    w = (idx - prev) / np.maximum(nxt - prev, 1)
    out = np.where(hp & hn, pv + w * (nv - pv), np.where(hp, pv, nv))
    return np.where(valid, a, out)


def spectral_indices(c):
    """c: [..., 6] bands -> [..., 5] indices (NDVI, NDBI, UI, MNDWI, BSI)."""
    B, G, R, N, S1, S2 = [c[..., j] for j in range(6)]
    e = 1e-6
    return np.stack([
        (N - R) / (N + R + e),
        (S1 - N) / (S1 + N + e),
        (S2 - N) / (S2 + N + e),
        (G - S1) / (G + S1 + e),
        ((S1 + R) - (N + B)) / ((S1 + R) + (N + B) + e),
    ], axis=-1)


def _base_features(d):
    """The organisers' 60 Notebook-3 features, same order and names."""
    cube, years = d["cube"], d["years"]
    obs = ~np.isnan(cube[:, :, 0])
    filled = np.stack([fill_gaps(cube[:, :, j]) for j in range(6)], axis=-1)
    idx = spectral_indices(filled)
    allc = np.concatenate([filled, idx], axis=-1)            # [P, Y, 11]
    early, late = years <= 2003, years >= 2004
    d1 = np.diff(filled, axis=1)
    cols, names = [], []

    def add(arr, nm):
        cols.append(arr); names.extend(nm)

    add(allc[:, :, :6].mean(1), [f"{b}_mean" for b in BANDS])
    add(allc[:, :, :6].std(1, ddof=1), [f"{b}_std" for b in BANDS])
    add(allc[:, :, 6:].mean(1), [f"{i}_mean" for i in INDICES])
    add(allc[:, :, 6:].std(1, ddof=1), [f"{i}_std" for i in INDICES])
    add(filled[:, early].mean(1), [f"{b}_early_mean" for b in BANDS])
    add(filled[:, early].std(1, ddof=1), [f"{b}_early_std" for b in BANDS])
    add(filled[:, late].mean(1), [f"{b}_late_mean" for b in BANDS])
    add(filled[:, late].std(1, ddof=1), [f"{b}_late_std" for b in BANDS])
    add(d1.mean(1), [f"d_{b}_mean" for b in BANDS])
    add(d1.std(1, ddof=1), [f"d_{b}_std" for b in BANDS])
    add(np.stack([obs[:, early].any(1), obs[:, late].any(1)], 1).astype(float),
        ["has_early_data", "has_late_data"])
    return np.concatenate(cols, axis=1), names


def year_medians(d):
    """City-wide median of each band/index for each year, from observed values.
    Unsupervised (uses no labels), so it can be computed for any new city."""
    raw = np.concatenate([d["cube"], spectral_indices(d["cube"])], axis=-1)   # [P, Y, 11]
    return np.nanmedian(raw, axis=0)                                           # [Y, 11]


def _v2_features(d, ymed):
    """Year-normalised, robust, change-point features (11 channels x 10 + 2)."""
    cube, years = d["cube"], d["years"]
    obs = ~np.isnan(cube[:, :, 0])
    raw = np.concatenate([cube, spectral_indices(cube)], axis=-1)      # NaN where unobserved
    norm = raw - ymed[None, :, :]                                      # remove scene/year effects
    S = np.stack([fill_gaps(norm[:, :, c]) for c in range(norm.shape[2])], axis=-1)   # [P, Y, 11]
    chn = BANDS + INDICES
    t = (years - years.mean()).astype(float)
    e_m = years <= 1995
    m_m = (years >= 1996) & (years <= 2007)
    l_m = years >= 2014

    # 3-year moving average to find the biggest sustained jump
    pad = np.concatenate([S[:, :1], S, S[:, -1:]], axis=1)
    sm = (pad[:, :-2] + pad[:, 1:-1] + pad[:, 2:]) / 3.0
    dsm = np.diff(sm, axis=1)
    jarg = np.abs(dsm).argmax(axis=1)                                   # [P, 11]
    jsize = np.take_along_axis(dsm, jarg[:, None, :], axis=1)[:, 0, :]
    jyear = (jarg + 1) / (len(years) - 1)

    q25, q50, q75 = np.percentile(S, [25, 50, 75], axis=1)
    early = np.median(S[:, e_m], axis=1)
    mid = np.median(S[:, m_m], axis=1)
    late = np.median(S[:, l_m], axis=1)
    slope = (S * t[None, :, None]).sum(1) / (t ** 2).sum()
    dmad = np.median(np.abs(np.diff(S, axis=1)), axis=1)

    blocks = [("med", q50), ("iqr", q75 - q25), ("early", early), ("mid", mid), ("late", late),
              ("late_minus_early", late - early), ("slope", slope), ("diff_mad", dmad),
              ("jump", jsize), ("jump_year", jyear)]
    X = np.concatenate([b for _, b in blocks], axis=1)
    names = [f"{c}_{nm}" for nm, _ in blocks for c in chn]
    extra = np.stack([obs[:, years <= 2003].mean(1), obs[:, years >= 2004].mean(1)], 1)
    return np.concatenate([X, extra], axis=1), names + ["obs_frac_early", "obs_frac_late"]


def neighbour_features(d, X, names, cols=None, size=5):
    """Mean of the chosen features over the size x size window around each pixel
    (only pixels present in the data count), plus building density in the window.
    Uses neighbours' FEATURES only, never their labels."""
    from scipy.ndimage import uniform_filter
    if cols is None:
        cols = [i for i, n in enumerate(names) if n.endswith("_med") or n.endswith("_late_minus_early")]
    px = d["px"] - d["px"].min()
    py = d["py"] - d["py"].min()
    H, W = int(py.max()) + 1, int(px.max()) + 1
    mask = np.zeros((H, W), np.float32)
    mask[py, px] = 1
    mden = uniform_filter(mask, size=size, mode="constant")
    out = [mden[py, px][:, None]]
    for c in cols:
        img = np.zeros((H, W), np.float32)
        img[py, px] = X[:, c]
        out.append((uniform_filter(img, size=size, mode="constant") / np.maximum(mden, 1e-6))[py, px][:, None])
    nn = [f"nbr{size}_density"] + [f"nbr{size}_{names[c]}" for c in cols]
    return np.concatenate(out, axis=1), nn


def build_features(d, fset="v2", ymed=None, use_coverage=False, nbr_size=0):
    """Return (X, feature_names, ymed).  fset: 'base' or 'v2'."""
    if fset == "base":
        X, names = _base_features(d)
        ymed = None
    else:
        if ymed is None:
            ymed = year_medians(d)
        X, names = _v2_features(d, ymed)
    if use_coverage:
        X = np.concatenate([X, d["coverage"][:, None]], axis=1)
        names = names + ["coverage"]
    if nbr_size:
        Xn, nn = neighbour_features(d, X, names, size=nbr_size)
        X = np.concatenate([X, Xn], axis=1)
        names = names + nn
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X, names, ymed


# ----------------------------------------------------------------------------
# 3. Scaling
# ----------------------------------------------------------------------------
class Scaler:
    """Standardise to mean 0 / std 1, then clip extreme values to +-6."""
    def fit(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd < 1e-9] = 1.0
        return self

    def transform(self, X):
        return np.clip((X - self.mu) / self.sd, -6, 6)


def scale_pair(Xm, Xa, mode="percity"):
    """mode='madrid'  : fit on Madrid, apply to both (organisers' baseline)
       mode='percity' : each city standardised with its own (unlabelled) pixels"""
    sm = Scaler().fit(Xm)
    sa = sm if mode == "madrid" else Scaler().fit(Xa)
    return sm.transform(Xm), sa.transform(Xa), sm, sa


# ----------------------------------------------------------------------------
# 4. Models
# ----------------------------------------------------------------------------
def balanced_weights(y):
    w = np.ones(len(y), dtype=float)
    for c in np.unique(y):
        w[y == c] = len(y) / (len(np.unique(y)) * (y == c).sum())
    return w


def training_weights(d, y=None, mode=None):
    """Extra per-square weights for learning (multiplied with the class balance).
    'boundary': squares whose construction year is within 3 years of a class boundary count less
                (their label is a coin toss: 1959 vs 1961 look the same from space).
    'coverage': squares mostly covered by buildings count more (their label is more reliable).
    None: all 1."""
    n = len(d["y"])
    if not mode or mode == "none":
        return np.ones(n)
    if mode == "boundary":
        ev = CLASS_EVENTS.get(str(d["city"]), 1960)
        dist = np.min(np.abs(d["wmy"][:, None] - np.array([ev, 1984, 2004])[None]), axis=1)
        return np.clip(dist / 3.0, 0.25, 1.0)
    if mode == "coverage":
        cov = np.nan_to_num(d["coverage"], nan=0.5)
        return 0.5 + cov
    raise ValueError(mode)


class XGBWrap:
    """XGBoost wants classes numbered 0..3; this wrapper keeps our classes 1..4."""
    def __init__(self, seed=SEED):
        self.classes_ = CLASSES
        self.m = xgb.XGBClassifier(n_estimators=700, learning_rate=0.05, max_depth=6,
                                   min_child_weight=5, subsample=0.8, colsample_bytree=0.6,
                                   reg_lambda=1.0, tree_method="hist", n_jobs=N_JOBS,
                                   random_state=seed, eval_metric="mlogloss", verbosity=0)

    def fit(self, X, y, sample_weight=None):
        self.m.fit(X, np.asarray(y) - 1, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)

    def predict(self, X):
        return self.predict_proba(X).argmax(1) + 1


def make_model(name="hgb", seed=SEED):
    if name == "rf":         # organisers' baseline settings
        return RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                      random_state=seed, n_jobs=N_JOBS)
    if name == "et":
        return ExtraTreesClassifier(n_estimators=500, class_weight="balanced", min_samples_leaf=2,
                                    random_state=seed, n_jobs=N_JOBS)
    if name == "lr":
        return LogisticRegression(C=0.5, max_iter=3000)
    if name == "xgb":
        if not HAS_XGB:
            raise SystemExit("xgboost is not installed. In a notebook cell run:  %pip install xgboost"
                             "  then restart the kernel.")
        return XGBWrap(seed)
    if name == "lgbm" and HAS_LGBM:
        return lgb.LGBMClassifier(n_estimators=700, learning_rate=0.04, num_leaves=63,
                                  min_child_samples=40, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.6, reg_lambda=1.0, random_state=seed,
                                  n_jobs=N_JOBS, verbose=-1, force_col_wise=True)
    # default / fallback: sklearn's gradient boosting (always installed)
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=500, max_leaf_nodes=48,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=30, random_state=seed)


def fit_model(name, X, y, seed=SEED, sample_weight=None):
    m = make_model(name, seed)
    w = balanced_weights(y) if sample_weight is None else sample_weight
    if name in ("rf", "et") and sample_weight is None:
        m.fit(X, y)            # forests use class_weight='balanced' internally
    else:
        m.fit(X, y, sample_weight=w)
    return m


# ----------------------------------------------------------------------------
# 5. Madrid cross-validation
# ----------------------------------------------------------------------------
def _w(y, idx, extra_w):
    """Class-balance weights for the training rows, times optional extra weights."""
    if extra_w is None:
        return None
    return balanced_weights(y[idx]) * extra_w[idx]


def spatial_groups(px, py, block=64):
    """Group pixels into square blocks of block x block pixels (64 px ~ 1.9 km)."""
    return (px // block) * 1_000_003 + (py // block)


def madrid_cv(X, y, px, py, model="hgb", folds=5, repeats=1, spatial=True, seed=SEED, verbose=True,
              extra_w=None):
    """Random stratified k-fold (x repeats) and spatial-block k-fold.
    Returns dict with mean/std macro F1 and the normalised confusion matrix."""
    res = {}
    f1s, yt, yp = [], [], []
    if verbose:
        print(f"  [{_t()}] model={model}, {X.shape[0]:,} pixels x {X.shape[1]} features, "
              f"{N_JOBS} CPU threads - fitting fold 1 ...", flush=True)
    for r in range(repeats):
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
        for k, (tr, va) in enumerate(skf.split(X, y)):
            m = fit_model(model, X[tr], y[tr], seed, _w(y, tr, extra_w))
            p = m.predict(X[va])
            f1s.append(f1_score(y[va], p, average="macro"))
            yt.append(y[va]); yp.append(p)
            if verbose:
                print(f"  [{_t()}] random fold {r * folds + k + 1}/{folds * repeats}: F1 = {f1s[-1]:.4f}",
                      flush=True)
    res["random_mean"], res["random_std"] = float(np.mean(f1s)), float(np.std(f1s))
    cm = confusion_matrix(np.concatenate(yt), np.concatenate(yp), labels=CLASSES).astype(float)
    res["confusion"] = cm / cm.sum(1, keepdims=True)
    if spatial:
        g = spatial_groups(px, py)
        sf = []
        for k, (tr, va) in enumerate(GroupKFold(folds).split(X, y, g)):
            m = fit_model(model, X[tr], y[tr], seed, _w(y, tr, extra_w))
            sf.append(f1_score(y[va], m.predict(X[va]), average="macro"))
            if verbose:
                print(f"  [{_t()}] spatial fold {k + 1}/{folds}: F1 = {sf[-1]:.4f}", flush=True)
        res["spatial_mean"], res["spatial_std"] = float(np.mean(sf)), float(np.std(sf))
    if verbose:
        msg = f"Madrid random CV: {res['random_mean']:.4f} +/- {res['random_std']:.4f}"
        if spatial:
            msg += f" | spatial CV: {res['spatial_mean']:.4f} +/- {res['spatial_std']:.4f}"
        print(msg)
    return res


# ----------------------------------------------------------------------------
# 6. Transfer methods (Madrid -> Amsterdam with n labelled pixels per class)
# ----------------------------------------------------------------------------
def _logp(P):
    return np.log(np.clip(P, 1e-6, 1.0))


def proto_proba(Xs, ys, Xq, temp=None):
    """Nearest class-mean ('prototype'), returned as soft probabilities."""
    protos = np.stack([Xs[ys == c].mean(0) for c in CLASSES])
    dist = np.sqrt(((Xq[:, None, :] - protos[None]) ** 2).sum(-1))
    if temp is None:
        temp = np.median(dist) / 4 + 1e-9
    z = -dist / temp
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _lr(C):
    return LogisticRegression(C=C, max_iter=2000)


def transfer_predict(method, Xs, ys, Xq, Ls=None, Lq=None, madrid_model=None,
                     Xm=None, ym=None, model_name="hgb", seed=SEED):
    """Return class-probabilities [len(Xq), 4] for the query pixels.

    proto  : nearest prototype in feature space (organisers' baseline; ignores Madrid model)
    recal  : logistic regression on the Madrid model's 4 log-probabilities
             (learns how Amsterdam's classes map onto Madrid's predictions; few parameters)
    stack  : logistic regression on [features + Madrid log-probabilities], strongly regularised
    blend  : average of recal, stack and proto probabilities
    joint  : retrain the boosted model on Madrid + the n Amsterdam pixels (up-weighted)
    zero   : Madrid model as-is (no Amsterdam labels)
    """
    n = len(ys) // 4
    if method == "zero":
        return madrid_model_proba(madrid_model, Xq) if Lq is None else np.exp(Lq)
    if method == "proto":
        return proto_proba(Xs, ys, Xq)
    if method == "recal":
        m = _lr(1.0).fit(Ls, ys)
        return m.predict_proba(Lq)
    if method == "stack":
        C = 0.05 if n <= 5 else (0.1 if n <= 50 else 0.3)
        m = _lr(C).fit(np.hstack([Xs, Ls]), ys)
        return m.predict_proba(np.hstack([Xq, Lq]))
    if method == "blend":
        return (transfer_predict("recal", Xs, ys, Xq, Ls, Lq)
                + transfer_predict("stack", Xs, ys, Xq, Ls, Lq)
                + transfer_predict("proto", Xs, ys, Xq)) / 3
    if method == "blend_em":
        # correct the Madrid model for Amsterdam's different class mix (estimated without labels)
        Ls2, Lq2 = em_prior_adjust(Ls, Lq)
        return transfer_predict("blend", Xs, ys, Xq, Ls2, Lq2)
    if method == "blend_tp":
        # prototypes refined with the unlabelled query squares (soft k-means)
        P0 = transfer_predict("blend", Xs, ys, Xq, Ls, Lq)
        Pp = refined_proto_proba(Xs, ys, Xq, P0)
        return (transfer_predict("recal", Xs, ys, Xq, Ls, Lq)
                + transfer_predict("stack", Xs, ys, Xq, Ls, Lq) + Pp) / 3
    if method in ("blend_st", "st_only"):
        # self-training: add the most confident guesses on unlabelled squares as extra examples
        P0 = transfer_predict("blend", Xs, ys, Xq, Ls, Lq)
        sel, lab = confident_pseudo_labels(P0, n)
        P1 = transfer_predict("blend", np.vstack([Xs, Xq[sel]]), np.concatenate([ys, lab]), Xq,
                              np.vstack([Ls, Lq[sel]]), Lq)
        return P1 if method == "st_only" else (P0 + P1) / 2
    if method == "joint":
        wm = balanced_weights(ym)
        wa = np.full(len(ys), 0.5 * wm.sum() / len(ys))   # Amsterdam half as heavy as all of Madrid
        X = np.vstack([Xm, Xs]); y = np.concatenate([ym, ys])
        m = fit_model(model_name, X, y, seed, sample_weight=np.concatenate([wm, wa]))
        return m.predict_proba(Xq)
    raise ValueError(method)


def em_prior_adjust(Ls, Lq, iters=100):
    """Saerens-style EM: estimate the new city's class mix from the Madrid model's own
    predictions on the unlabelled squares, then re-weight the log-probabilities.
    The Madrid model was trained with balanced class weights, so its 'training mix' is 25% each."""
    P = np.exp(Lq)
    P = P / P.sum(1, keepdims=True)
    train = np.full(4, 0.25)
    pi = P.mean(0)
    for _ in range(iters):
        A = P * (pi / train)
        A /= A.sum(1, keepdims=True)
        new = A.mean(0)
        if np.abs(new - pi).max() < 1e-6:
            break
        pi = new
    shift = np.log(pi / train)
    return Ls + shift, Lq + shift


def refined_proto_proba(Xs, ys, Xq, P0, iters=3, support_share=0.3):
    """Soft k-means: class centres from the labelled examples plus the unlabelled squares
    weighted by how sure the current guess is (squared probability)."""
    P = P0
    for _ in range(iters):
        W = P ** 2
        protos = []
        for k, c in enumerate(CLASSES):
            xs = Xs[ys == c]
            pool_w = W[:, k].sum() + 1e-9
            pool_c = (Xq * W[:, k:k + 1]).sum(0) / pool_w
            protos.append(support_share * xs.mean(0) + (1 - support_share) * pool_c)
        protos = np.stack(protos)
        dist = np.sqrt(((Xq[:, None, :] - protos[None]) ** 2).sum(-1))
        z = -dist / (np.median(dist) / 4 + 1e-9)
        z -= z.max(1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(1, keepdims=True)
    return P


def confident_pseudo_labels(P0, n):
    """Per class, the most confident unlabelled squares (same number for every class)."""
    k = int(min(max(10 * n, 200), 1500))
    lab = P0.argmax(1) + 1
    conf = P0.max(1)
    sel = []
    for c in CLASSES:
        idx = np.where(lab == c)[0]
        idx = idx[np.argsort(-conf[idx])][:k]
        sel.append(idx)
    sel = np.concatenate(sel)
    return sel, lab[sel]


def madrid_model_proba(model, X):
    P = model.predict_proba(X)
    out = np.zeros((len(X), 4))
    for j, c in enumerate(model.classes_):
        out[:, int(c) - 1] = P[:, j]
    return out


def sample_support(y, n, rng):
    return np.concatenate([rng.choice(np.where(y == c)[0], n, replace=False) for c in CLASSES])


# ---- Spatial smoothing (Amsterdam step) ----
# Building age is strongly spatially clustered (neighbours almost always share a class),
# so after the normal per-square prediction we pull each square's class probabilities
# towards the average of its neighbours'. The n labelled support squares stay fixed at
# their TRUE class and pull their neighbours too. This uses only predictions and the
# allowed support labels - never the hidden query labels - and changes the Amsterdam step
# only (no Madrid retraining). A method suffix picks the window size:
#   _sm  -> 5x5 window,  _sm3 -> 3x3,  _sm9 -> 9x9   (keep 0.5 own opinion, 2 rounds)
SMOOTH = {"_sm": (5, 0.5, 2), "_sm3": (3, 0.5, 2), "_sm9": (9, 0.5, 2)}   # suffix -> (window, keep, rounds)


def split_smooth(method):
    """'blend_st_sm' -> ('blend_st', (5, 0.5, 2));  'blend' -> ('blend', None)."""
    for suf in sorted(SMOOTH, key=len, reverse=True):
        if method.endswith(suf):
            return method[: -len(suf)], SMOOTH[suf]
    return method, None


def spatial_smooth(P, px, py, size=5, keep=0.5, rounds=2, fixed=None):
    """Pull each square's class probabilities towards the mean of its neighbours
    (size x size window; only squares present in the data count).
    keep = share of the square's own opinion kept each round.
    fixed = (index, labels): known squares stay one-hot at their true class."""
    from scipy.ndimage import uniform_filter
    x = px - px.min(); y = py - py.min()
    H, W = int(y.max()) + 1, int(x.max()) + 1
    mask = np.zeros((H, W), np.float32); mask[y, x] = 1
    den = uniform_filter(mask, size=size, mode="constant")[y, x]
    P = P.copy()
    if fixed is not None:
        idx, lab = fixed
        P[idx] = np.eye(4)[np.asarray(lab) - 1]
    for _ in range(rounds):
        nb = np.zeros_like(P)
        for k in range(4):
            img = np.zeros((H, W), np.float32); img[y, x] = P[:, k]
            nb[:, k] = uniform_filter(img, size=size, mode="constant")[y, x] / np.maximum(den, 1e-6)
        P = keep * P + (1 - keep) * nb
        if fixed is not None:
            P[idx] = np.eye(4)[np.asarray(lab) - 1]
        P /= P.sum(1, keepdims=True)
    return P


def transfer_eval(Xa, ya, madrid_model, methods=("proto", "recal", "stack", "blend"),
                  shots=SHOTS, draws=20, seed=SEED, Xm=None, ym=None, model_name="hgb",
                  joint_draws=5, verbose=True, px=None, py=None):
    """Repeat: draw n labelled Amsterdam pixels per class, adapt, score macro F1 on the rest.
    Returns {method: {n: [f1 per draw]}} plus the zero-shot F1."""
    La = _logp(madrid_model_proba(madrid_model, Xa))
    zero = f1_score(ya, La.argmax(1) + 1, average="macro")
    if verbose:
        print(f"[{_t()}] zero-shot Amsterdam F1 = {zero:.4f}")
    out = {m: {n: [] for n in shots} for m in methods}
    for n in shots:
        for d in range(draws):
            rng = np.random.default_rng(seed + 1000 * n + d)
            s = sample_support(ya, n, rng)
            q = np.ones(len(ya), bool); q[s] = False
            cache = {}
            for m in methods:
                if m == "joint" and d >= joint_draws:
                    continue
                base, sm = split_smooth(m)
                if base not in cache:
                    cache[base] = transfer_predict(base, Xa[s], ya[s], Xa[q], La[s], La[q],
                                                   madrid_model, Xm, ym, model_name, seed)
                P = cache[base]
                if sm is not None:
                    if px is None:
                        raise ValueError("smoothing methods need px, py")
                    full = np.zeros((len(ya), 4)); full[q] = P
                    full = spatial_smooth(full, px, py, *sm, fixed=(np.where(~q)[0], ya[~q]))
                    P = full[q]
                out[m][n].append(f1_score(ya[q], P.argmax(1) + 1, average="macro"))
        if verbose:
            print(f"[{_t()}] n={n:>3}: " + "  ".join(
                f"{m}={np.mean(out[m][n]):.4f}+/-{np.std(out[m][n]):.4f}" for m in methods))
    return out, zero


# ----------------------------------------------------------------------------
# 7. Results log
# ----------------------------------------------------------------------------
def log_results(path, experiment, cv, transfer, zero, notes=""):
    rows = []
    base = dict(experiment=experiment, time=time.strftime("%Y-%m-%d %H:%M"), notes=notes,
                madrid_random=cv.get("random_mean"), madrid_random_std=cv.get("random_std"),
                madrid_spatial=cv.get("spatial_mean"), madrid_spatial_std=cv.get("spatial_std"),
                zero_shot=zero)
    for m, by_n in transfer.items():
        for n, f in by_n.items():
            rows.append({**base, "method": m, "n": n, "f1_mean": np.mean(f), "f1_std": np.std(f), "draws": len(f)})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    return df


# Folder layout: every model has its own folder under runs/
MODEL_DIRS = {"lgbm": "lightgbm", "xgb": "xgboost", "rf": "random_forest", "et": "extra_trees",
              "hgb": "sklearn_boosting", "lr": "logistic_regression"}
COMPARISON = {"v2_lgbm_nbr": "LightGBM", "cmp_xgb": "XGBoost", "cmp_rf": "Random Forest",
              "cmp_et": "Extra Trees", "cmp_hgb": "sklearn boosting", "cmp_lr": "Logistic regression"}


def run_dir(model, smoke=False):
    """runs/<model folder>, or runs/<model folder>/smoke for quick test runs."""
    d = os.path.join("runs", MODEL_DIRS.get(model, model))
    return os.path.join(d, "smoke") if smoke else d


def all_experiments(include_smoke=False):
    """Every experiment row from every runs/*/results/experiments.csv (plus the old results/results.csv)."""
    import glob
    files = glob.glob("runs/*/results/experiments.csv")
    if include_smoke:
        files += glob.glob("runs/*/smoke/results/experiments.csv")
    if os.path.exists("results/results.csv"):
        files.append("results/results.csv")
    if not files:
        raise SystemExit("No experiment results found under runs/ yet.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summary(path=None):
    """One row per experiment+method: Madrid scores, F1 at each n, and the average.
    path: one CSV file, or None to combine all runs/*/results/experiments.csv."""
    df = pd.read_csv(path) if isinstance(path, str) else (path if path is not None else all_experiments())
    t = df.pivot_table(index=["experiment", "method"], columns="n", values="f1_mean", aggfunc="last")
    t.columns = [f"n={c}" for c in t.columns]
    t["avg"] = t.mean(1)
    meta = df.groupby(["experiment", "method"])[["madrid_random", "madrid_spatial", "zero_shot"]].last()
    return meta.join(t).round(4).sort_values("avg", ascending=False)


def compare_models(path=None, method="blend", include_smoke=False, save=True):
    """Model comparison table: one row per model, same inputs (v2 + neighbours), same transfer
    method. Saves runs/comparison/model_comparison.csv and model_comparison.png."""
    df = pd.read_csv(path) if path else all_experiments(include_smoke)
    df = df.copy()
    if not include_smoke:
        df = df[~df["experiment"].str.endswith("_SMOKE")]
    df["base_exp"] = df["experiment"].str.replace("_SMOKE", "", regex=False)
    df = df[df["base_exp"].isin(COMPARISON) & (df["method"] == method)]
    if df.empty:
        raise SystemExit("No model-comparison runs found yet (v2_lgbm_nbr / cmp_*).")
    s = summary(df.assign(experiment=df["base_exp"].map(COMPARISON))).reset_index()
    s = s.drop(columns=["method"]).rename(columns={"experiment": "model"}).set_index("model")
    s = s.sort_values("avg", ascending=False)
    if save:
        import matplotlib.pyplot as plt
        os.makedirs("runs/comparison", exist_ok=True)
        s.to_csv("runs/comparison/model_comparison.csv")
        cols = [c for c in ["madrid_random", "madrid_spatial", "n=25", "avg"] if c in s.columns]
        labels = {"madrid_random": "Madrid", "madrid_spatial": "Madrid (strict test)",
                  "n=25": "Amsterdam, 25 examples", "avg": "Amsterdam, average"}
        colors = ["#14213D", "#3A6EA5", "#D9661F", "#F2A365"]
        fig, ax = plt.subplots(figsize=(14, 7))
        x = np.arange(len(s)); w = 0.8 / len(cols)
        for i, c in enumerate(cols):
            ax.bar(x + (i - (len(cols) - 1) / 2) * w, s[c], w, label=labels[c], color=colors[i])
        ax.set_xticks(x); ax.set_xticklabels(s.index, fontsize=12)
        lo = np.nanmin(s[cols].values)
        ax.set_ylim(max(0, lo - 0.05), min(1, np.nanmax(s[cols].values) + 0.03))
        ax.set_ylabel("Score (macro F1)"); ax.legend(ncol=4, fontsize=11, frameon=False)
        ax.set_title("Same inputs, different models"); ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        plt.tight_layout(); plt.savefig("runs/comparison/model_comparison.png", dpi=150); plt.show()
        print("Saved runs/comparison/model_comparison.csv and model_comparison.png")
    return s


# ----------------------------------------------------------------------------
# 8. Final submission objects
# ----------------------------------------------------------------------------
class Stage1:
    """Everything needed to apply the Madrid model to a new city."""
    def __init__(self, fset, model_name, use_coverage=False, nbr_size=0, extra_clean=False,
                 scaling="percity", seed=SEED, weighting=None):
        self.weighting = weighting
        self.fset, self.model_name, self.use_coverage = fset, model_name, use_coverage
        self.nbr_size, self.extra_clean, self.scaling, self.seed = nbr_size, extra_clean, scaling, seed

    def features(self, d, scaler=None, ymed=None):
        X, names, ymed = build_features(d, self.fset, ymed, self.use_coverage, self.nbr_size)
        if scaler is None:
            scaler = Scaler().fit(X) if self.scaling == "percity" else self.scaler
        return scaler.transform(X), names, scaler, ymed

    def fit(self, d_madrid):
        Xraw, self.names, self.ymed_madrid = build_features(d_madrid, self.fset, None,
                                                            self.use_coverage, self.nbr_size)
        self.scaler = Scaler().fit(Xraw)
        X = self.scaler.transform(Xraw)
        y = d_madrid["y"]
        w = None
        if getattr(self, "weighting", None) not in (None, "none"):
            w = balanced_weights(y) * training_weights(d_madrid, y, self.weighting)
        self.model = fit_model(self.model_name, X, y, self.seed, w)
        return self

    def proba(self, X):
        return madrid_model_proba(self.model, X)

    def predict(self, d, context=None):
        """Predict Madrid pixels (e.g. a hidden Madrid test set). context = the provided
        Madrid data, so neighbourhood features see all known pixels."""
        dd = concat_cities(context, d) if context is not None else d
        X, _, _, _ = self.features(dd, self.scaler, self.ymed_madrid)
        return self.proba(X[-len(d["y"]):]).argmax(1) + 1


class AdaptedModel:
    """Stage-1 model + the Amsterdam (or any city) adaptation. Use .predict(d_city)."""
    def __init__(self, stage1, method, scaler, ymed, Xs, ys, Ls):
        self.stage1, self.method, self.scaler, self.ymed = stage1, method, scaler, ymed
        self.Xs, self.ys, self.Ls = Xs, ys, Ls

    def predict_proba_X(self, X):
        L = _logp(self.stage1.proba(X))
        base = split_smooth(self.method)[0]           # smoothing is applied later, in predict()
        return transfer_predict(base, self.Xs, self.ys, X, self.Ls, L, self.stage1.model)

    def predict(self, d_city, context=None):
        """Predict pixels of the adapted city. context = the provided city data (optional),
        so neighbourhood features see all known pixels when d_city is a separate test set.
        If the method has a smoothing suffix (_sm/_sm3/_sm9), the per-square probabilities are
        pulled towards their neighbours over ALL rows of dd, with any present support squares
        fixed to their true labels. Without a suffix, behaviour is unchanged."""
        dd = concat_cities(context, d_city) if context is not None else d_city
        X, _, _, _ = self.stage1.features(dd, self.scaler, self.ymed)
        base, sm = split_smooth(self.method)
        if sm is None:
            return self.predict_proba_X(X[-len(d_city["y"]):]).argmax(1) + 1
        # smoothing: probabilities for every row of dd, then pull towards neighbours
        P = self.predict_proba_X(X)
        fixed = None
        keys = getattr(self, "support_keys", None)
        if keys:
            kmap = {k: i for i, k in enumerate(zip(dd["px"].tolist(), dd["py"].tolist()))}
            idx, lab = [], []
            for key, yy in zip(keys, self.ys):
                i = kmap.get(tuple(key))
                if i is not None:
                    idx.append(i); lab.append(yy)
            if idx:
                fixed = (np.asarray(idx), np.asarray(lab))
        P = spatial_smooth(P, dd["px"], dd["py"], *sm, fixed=fixed)
        return P[-len(d_city["y"]):].argmax(1) + 1


def adapt(stage1, d_city, n, seed=SEED, method="blend"):
    """Draw n labelled pixels per class from d_city (fixed seed) and adapt Stage 1.
    Returns (adapted_model, support_index)."""
    X, _, scaler, ymed = stage1.features(d_city)
    rng = np.random.default_rng(seed)
    s = sample_support(d_city["y"], n, rng)
    L = _logp(stage1.proba(X[s]))
    am = AdaptedModel(stage1, method, scaler, ymed, X[s], d_city["y"][s], L)
    am.support_keys = list(zip(d_city["px"][s].tolist(), d_city["py"][s].tolist()))
    return am, s


# ----------------------------------------------------------------------------
# 9. Slide figure
# ----------------------------------------------------------------------------
def plot_f1_vs_n(transfer_by_n, madrid_cv_res=None, zero=None, title="", path=None):
    """transfer_by_n: {n: [f1 per draw]} for the chosen method(s) - or {label: {n: [...]}}."""
    import matplotlib.pyplot as plt
    if all(isinstance(k, (int, np.integer)) for k in transfer_by_n):
        transfer_by_n = {"Our transfer": transfer_by_n}
    fig, ax = plt.subplots(figsize=(8, 5))
    for lab, by_n in transfer_by_n.items():
        ns = sorted(by_n)
        ax.errorbar(np.log2(ns), [np.mean(by_n[n]) for n in ns], yerr=[np.std(by_n[n]) for n in ns],
                    marker="o", capsize=4, linewidth=2, label=lab)
    if madrid_cv_res:
        ax.axhline(madrid_cv_res["random_mean"], ls="--", c="green",
                   label=f"Madrid CV {madrid_cv_res['random_mean']:.3f}")
    if zero is not None:
        ax.axhline(zero, ls=":", c="grey", label=f"Zero-shot {zero:.3f}")
    ns = sorted(next(iter(transfer_by_n.values())))
    ax.set_xticks(np.log2(ns)); ax.set_xticklabels([f"{n}\n(log2={np.log2(n):.1f})" for n in ns])
    ax.set_xlabel("Labelled Amsterdam pixels per class (n)")
    ax.set_ylabel("Macro F1 (mean +/- std)")
    ax.set_title(title or "Amsterdam macro F1 vs log2(n)")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
    plt.show()
