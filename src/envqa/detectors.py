"""Anomaly detectors: robust statistics (median/MAD z-scores, CUSUM) and Isolation Forest.

All features are causal: rolling statistics are computed on a trailing window and shifted by one
step, so the score at time t uses data up to t only. Fitting and threshold choice take a
training mask; `assert_train_only` guards against test data leaking into them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import evaluate

MAD_TO_SIGMA = 1.4826


def rolling_median(df: pd.DataFrame | pd.Series, window: int, min_periods: int):
    return df.rolling(window, min_periods=min_periods).median().shift(1)


def robust_z(e: pd.DataFrame | pd.Series, window: int, min_periods: int, floor: float):
    """(e - trailing median) / (1.4826 * trailing MAD), trailing = previous `window` steps."""
    center = rolling_median(e, window, min_periods)
    dev = (e - center).abs()
    # MAD of the trailing window about its own median, approximated by the trailing median of the
    # absolute deviations from the trailing centre (both causal)
    mad = dev.rolling(window, min_periods=min_periods).median().shift(1)
    scale = np.maximum(MAD_TO_SIGMA * mad, floor)
    return (e - center) / scale


def spatial_residual(lx: pd.DataFrame) -> pd.DataFrame:
    """Each column minus the row-wise median of the other columns (same time step)."""
    out = {}
    for c in lx.columns:
        out[c] = lx[c] - lx.drop(columns=c).median(axis=1, skipna=True)
    return pd.DataFrame(out, index=lx.index)


def cusum(z: pd.DataFrame, k: float, h: float) -> pd.DataFrame:
    """Two-sided tabular CUSUM of standardised residuals; True while either side exceeds h.

    S+_t = max(0, S+_{t-1} + z_t - k), S-_t = max(0, S-_{t-1} - z_t - k); a side is reset to 0 after
    it exceeds h (so a persistent fault re-alarms every few steps rather than once). NaN z leaves the
    statistics unchanged.
    """
    zv = z.to_numpy(dtype=float)
    out = np.zeros(zv.shape, dtype=bool)
    sp = np.zeros(zv.shape[1])
    sn = np.zeros(zv.shape[1])
    for i in range(zv.shape[0]):
        zi = zv[i]
        ok = ~np.isnan(zi)
        sp = np.where(ok, np.maximum(0.0, sp + np.nan_to_num(zi) - k), sp)
        sn = np.where(ok, np.maximum(0.0, sn - np.nan_to_num(zi) - k), sn)
        hit = (sp > h) | (sn > h)
        out[i] = hit & ok
        sp = np.where(sp > h, 0.0, sp)
        sn = np.where(sn > h, 0.0, sn)
    return pd.DataFrame(out, index=z.index, columns=z.columns)


def assert_train_only(index: pd.Index, train_mask) -> None:
    tm = np.asarray(train_mask, dtype=bool)
    if len(tm) != len(index):
        raise ValueError("train mask length does not match the data")
    if not tm.any():
        raise ValueError("empty training period")


# ---------------------------------------------------------------- air: multi-region hourly PM2.5

def air_features(wide: pd.DataFrame, window: int = 720, min_periods: int = 168) -> dict[str, pd.DataFrame]:
    """Causal features per region and hour, all on the log1p scale."""
    lx = np.log1p(wide.clip(lower=0))
    es = spatial_residual(lx)
    zs = robust_z(es, window, min_periods, floor=0.05)
    d1 = lx.diff()
    zt = robust_z(d1, window, min_periods, floor=0.05)
    from .qaflags import run_length_equal
    rl = wide.apply(run_length_equal)
    copy_rl = pd.DataFrame(0, index=wide.index, columns=wide.columns, dtype=float)
    cols = list(wide.columns)
    for a in cols:
        best = pd.Series(0.0, index=wide.index)
        for b in cols:
            if a == b:
                continue
            eq = (wide[a] == wide[b]) & wide[a].notna()
            grp = (~eq).cumsum()
            best = np.maximum(best, eq.groupby(grp).cumsum().astype(float))
        copy_rl[a] = best
    return {"lx": lx, "es": es, "zs": zs, "d1": d1, "zt": zt, "rl": rl.astype(float), "copy_rl": copy_rl}


def robust_air_flags(feat: dict, k: float, k_c: float = 1.0, h_c: float = np.inf) -> pd.DataFrame:
    """|z_spatial| > k, or two-sided CUSUM of z_spatial above h_c (persistent offsets)."""
    zs = feat["zs"]
    m = zs.abs() > k
    if np.isfinite(h_c):
        m = m | cusum(zs.clip(-k, k), k_c, h_c)
    return m & zs.notna()


def iforest_matrix(feat: dict) -> tuple[np.ndarray, pd.MultiIndex]:
    """Stack per-region features into a cell-level design matrix (rows = (time, region))."""
    hours = feat["lx"].index.hour.to_numpy()
    parts = []
    for c in feat["lx"].columns:
        df = pd.DataFrame({
            "zs": feat["zs"][c], "zt": feat["zt"][c], "lx": feat["lx"][c], "d1": feat["d1"][c],
            "rl": np.log1p(feat["rl"][c]), "copy_rl": np.log1p(feat["copy_rl"][c]),
            "hs": np.sin(2 * np.pi * hours / 24), "hc": np.cos(2 * np.pi * hours / 24),
        }, index=feat["lx"].index)
        df["region"] = c
        parts.append(df)
    big = pd.concat(parts)
    big = big.set_index("region", append=True)
    return big, big.index


def fit_iforest(X: pd.DataFrame, train_mask, seed: int = 0, n_estimators: int = 200,
                max_samples: int = 4096) -> IsolationForest:
    assert_train_only(X.index, train_mask)
    Xt = X[np.asarray(train_mask, bool)].dropna()
    model = IsolationForest(n_estimators=n_estimators, max_samples=min(max_samples, len(Xt)),
                            random_state=seed, n_jobs=1)
    model.fit(Xt.to_numpy())
    return model


def iforest_score(model: IsolationForest, X: pd.DataFrame) -> pd.Series:
    """Anomaly score, higher = more anomalous (negated sklearn score_samples). NaN rows stay NaN."""
    ok = X.notna().all(axis=1).to_numpy()
    s = np.full(len(X), np.nan)
    if ok.any():
        s[ok] = -model.score_samples(X.to_numpy()[ok])
    return pd.Series(s, index=X.index)


def best_threshold(score: pd.Series, truth: pd.Series, train_mask, quantiles) -> tuple[float, float, list]:
    """Pick the score quantile (computed on training rows) with the best training F1."""
    tm = np.asarray(train_mask, bool)
    s = score[tm]
    t = truth[tm]
    ok = s.notna().to_numpy()
    grid = []
    for q in quantiles:
        thr = float(np.nanquantile(s.to_numpy(), q))
        c = evaluate.confusion((s.to_numpy()[ok] > thr), t.to_numpy()[ok])
        grid.append({"quantile": q, "threshold": thr, **c})
    best = max(grid, key=lambda g: (np.nan_to_num(g["f1"]), -g["quantile"]))
    return best["threshold"], best["quantile"], grid


# ---------------------------------------------------------------- water: multivariate minutely

def water_features(df: pd.DataFrame, cols, short: int = 30, long: int = 1440) -> pd.DataFrame:
    """Per variable: deviation from the trailing `short`-step median, scaled by the trailing
    `long`-step MAD of 1-step changes; plus the 1-step change itself, also robust-scaled."""
    feats = {}
    for c in cols:
        x = df[c]
        med = x.rolling(short, min_periods=max(5, short // 3)).median().shift(1)
        d1 = x.diff()
        mad = d1.abs().rolling(long, min_periods=long // 4).median().shift(1)
        scale = np.maximum(MAD_TO_SIGMA * mad, 1e-9 + 1e-6 * x.abs().rolling(long, min_periods=long // 4).median().shift(1))
        feats[f"{c}_dev"] = (x - med) / scale
        feats[f"{c}_d1"] = d1 / scale
    return pd.DataFrame(feats, index=df.index)


def persist(mask: pd.Series, extend: int) -> pd.Series:
    """Keep a flag on for `extend` further steps after it was last raised (causal smoothing)."""
    if extend <= 0:
        return mask.fillna(False).astype(bool)
    return mask.fillna(False).astype(int).rolling(extend + 1, min_periods=1).max().astype(bool)
