"""Air monitoring QA pipeline: timestamp repair, rule flags, detectors, evaluation.

Inputs are the two NEA channels described in envqa.air. Two kinds of labels are used, both built
by this project from public records and documented in docs/methods.md:

* revision labels: a real-time (API) reading that differs from the value later published in the
  archive by at least REVISION_THRESHOLD ug/m3 is treated as "unreliable in real time";
* haze episodes: dates from NEA advisories and news reports, in data/events_air.csv.

Synthetic faults injected into the archive give a third, clearly synthetic, test set.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import air, config, detectors, evaluate, psi, qaflags

REVISION_THRESHOLD = 10.0   # ug/m3; sensitivity at 5 and 20 is reported
SPLIT = pd.Timestamp("2019-01-01 01:00")  # first hour of the held-out period
H = pd.Timedelta(hours=1)

# a-priori rule thresholds (documented in docs/qa_flags.md); not tuned
RULES = {
    "RANGE": {"lo": 0.0, "hi": 1000.0},          # instrument range of beta-attenuation PM2.5 monitors
    "RATE": {"max_step": 60.0},                   # ug/m3 per hour
    "FLAT": {"min_run": 8},                       # identical hourly values
    "REGION_DEV": {"abs_thr": 40.0, "rel_thr": 1.5},
    "REGION_COPY": {"min_run": 24},
}
FAULT_CODES = ["RANGE", "RATE", "FLAT", "REGION_DEV", "REGION_COPY"]

ROBUST_GRID = {"k": [4.0, 5.0, 6.0, 8.0, 10.0, 12.0], "h_c": [np.inf, 20.0, 40.0]}
IF_QUANTILES = [0.990, 0.995, 0.997, 0.998, 0.999, 0.9995]


# ------------------------------------------------------------------ loading

def load_archive():
    """Archive PM2.5 on a regular hourly index after timestamp repair. Returns (wide, flags, repairs)."""
    raw = air.read_archive_raw(air.archive_path("historical_1hr_pm25"))
    parsed = air.parse_archive_timestamps(raw["timestamp_text"])
    flags, rep = qaflags.check_timestamps(parsed, H, "archive_pm25", raw["timestamp_text"])
    vals = raw[list(config.REGIONS)].apply(lambda s: pd.to_numeric(s, errors="coerce")).astype(float)
    vals.index = rep.values
    vals = vals[vals.index.notna()]
    vals = vals[~vals.index.duplicated(keep="first")].sort_index()
    idx = pd.date_range(vals.index.min(), vals.index.max(), freq="h")
    wide = vals.reindex(idx)
    repairs = flags[flags["code"] == "TS_REPAIRED"].copy()
    return wide, flags, repairs


def load_feed(long: pd.DataFrame | None = None):
    """Real-time PM2.5 on a regular hourly index. Returns (wide, long table, feed flags)."""
    if long is None:
        p = config.CACHE / "derived_api_pm25_long.parquet"
        long = pd.read_parquet(p) if p.exists() else air.load_api_long("pm25")
    wide = air.api_wide(long, "pm25_one_hourly")
    idx = pd.date_range(wide.index.min(), wide.index.max(), freq="h")
    wide = wide.reindex(idx)
    fl = []
    one = long.drop_duplicates(["timestamp", "query"])
    stale = one[(one["query"] == "date_time") & (one["timestamp"].dt.hour != 0)]
    if len(stale):
        fl.append(qaflags._records("feed_pm25", "*", stale["timestamp"], "FEED_STALE", np.nan, np.nan, np.nan,
                                   "date_time query for 00:00 returned this reading"))
    lat = (one["update_timestamp"] - one["timestamp"])
    late = one[lat > pd.Timedelta(hours=2)].drop_duplicates("timestamp")
    if len(late):
        fl.append(qaflags._records("feed_pm25", "*", late["timestamp"], "FEED_LATE",
                                   (lat[late.index] / pd.Timedelta(minutes=1)).values, np.nan, 120.0,
                                   "minutes from reading time to publication"))
    return wide, long, qaflags.concat(fl)


# ------------------------------------------------------------------ rule flags

def rule_flags(wide: pd.DataFrame, dataset: str) -> pd.DataFrame:
    r = RULES
    return qaflags.concat([
        qaflags.flag_missing(wide, dataset),
        qaflags.flag_range(wide, r["RANGE"]["lo"], r["RANGE"]["hi"], dataset),
        qaflags.flag_rate(wide, r["RATE"]["max_step"], dataset),
        qaflags.flag_flatline(wide, r["FLAT"]["min_run"], dataset),
        qaflags.flag_region_deviation(wide, r["REGION_DEV"]["abs_thr"], r["REGION_DEV"]["rel_thr"], dataset),
        qaflags.flag_region_copy(wide, r["REGION_COPY"]["min_run"], dataset),
    ])


def rule_mask(flags: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    return qaflags.flagged_mask(flags, wide.index, wide.columns, FAULT_CODES)


# ------------------------------------------------------------------ revision labels

def revision_labels(feed: pd.DataFrame, archive: pd.DataFrame, threshold: float = REVISION_THRESHOLD):
    """(label mask, comparable mask, signed difference feed - archive) on the feed's index."""
    a = archive.reindex(feed.index)[feed.columns]
    diff = feed - a
    comparable = feed.notna() & a.notna()
    lab = (diff.abs() >= threshold) & comparable
    return lab, comparable, diff


# ------------------------------------------------------------------ detectors

def tune_robust(feat, labels, comparable, train_rows) -> tuple[dict, pd.DataFrame]:
    grid = []
    tr = np.asarray(train_rows, bool)
    for k in ROBUST_GRID["k"]:
        for h in ROBUST_GRID["h_c"]:
            m = detectors.robust_air_flags({"zs": feat["zs"][tr]}, k=k, h_c=h)
            c = evaluate.confusion(m[comparable[tr]].to_numpy()[comparable[tr].to_numpy()],
                                   labels[tr].to_numpy()[comparable[tr].to_numpy()])
            grid.append({"k": k, "h_c": h, **c})
    g = pd.DataFrame(grid)
    best = g.sort_values(["f1", "k"], ascending=[False, False]).iloc[0]
    return {"k": float(best["k"]), "h_c": float(best["h_c"])}, g


def stack(mask: pd.DataFrame) -> pd.Series:
    s = mask.stack(future_stack=True)
    s.index = s.index.set_names(["time", "region"])
    return s


def iforest_pipeline(feat, labels, comparable, train_rows, seed=0):
    X, _ = detectors.iforest_matrix(feat)
    X.index = X.index.set_names(["time", "region"])
    t = X.index.get_level_values(0)
    tr_cells = np.isin(t, feat["lx"].index[np.asarray(train_rows, bool)])
    model = detectors.fit_iforest(X, tr_cells, seed=seed)
    score = detectors.iforest_score(model, X)
    lab = stack(labels).reindex(X.index).fillna(False).astype(bool)
    comp = stack(comparable).reindex(X.index).fillna(False).astype(bool)
    valid = comp & score.notna()
    thr, q, grid = detectors.best_threshold(score[valid], lab[valid], tr_cells[valid.to_numpy()], IF_QUANTILES)
    flag = (score > thr).fillna(False)
    mask = flag.unstack("region").reindex(columns=feat["lx"].columns).fillna(False).astype(bool)
    return mask, {"threshold": thr, "quantile": q}, pd.DataFrame(grid), score


GBM_QUANTILES = [0.990, 0.995, 0.997, 0.998, 0.999, 0.9995]
GBM_FIT_END = pd.Timestamp("2018-01-01 01:00")  # fit 2016-2017, choose the threshold on 2018


def gbm_design(feat) -> pd.DataFrame:
    X, _ = detectors.iforest_matrix(feat)
    X.index = X.index.set_names(["time", "region"])
    reg = X.index.get_level_values(1)
    for c in feat["lx"].columns:
        X[f"is_{c}"] = (reg == c).astype(float)
    return X


def gbm_pipeline(feat, labels, comparable, seed=0):
    """Supervised gradient boosting on the revision labels: fit on 2016-2017, pick the score
    quantile with the best F1 on 2018, never look at 2019 onward. Returns (mask, params, grid, model)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    X = gbm_design(feat)
    t = X.index.get_level_values(0)
    lab = stack(labels).reindex(X.index).fillna(False).astype(bool)
    comp = stack(comparable).reindex(X.index).fillna(False).astype(bool)
    fit = (t < GBM_FIT_END) & comp.to_numpy()
    val = (t >= GBM_FIT_END) & (t < SPLIT) & comp.to_numpy()
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                           l2_regularization=1.0, random_state=seed)
    model.fit(X[fit].to_numpy(), lab[fit].to_numpy())
    p = pd.Series(model.predict_proba(X.to_numpy())[:, 1], index=X.index)
    grid = []
    pv = p[val]
    for q in GBM_QUANTILES:
        thr = float(np.quantile(pv.to_numpy(), q))
        c = evaluate.confusion(pv.to_numpy() > thr, lab[val].to_numpy())
        grid.append({"quantile": q, "threshold": thr, **c})
    best = max(grid, key=lambda g: (np.nan_to_num(g["f1"]), -g["quantile"]))
    mask = (p > best["threshold"]).unstack("region").reindex(columns=feat["lx"].columns).fillna(False).astype(bool)
    return mask, {"threshold": best["threshold"], "quantile": best["quantile"]}, pd.DataFrame(grid), model


def evaluate_cells(mask: pd.DataFrame, labels: pd.DataFrame, comparable: pd.DataFrame, rows) -> dict:
    r = np.asarray(rows, bool)
    comp = comparable[r].to_numpy()
    return evaluate.confusion(mask[r].to_numpy()[comp], labels[r].to_numpy()[comp])


# ------------------------------------------------------------------ synthetic faults

FAULT_TYPES = ("spike", "stuck", "offset", "drift", "copy", "zero")


def inject_faults(base: pd.DataFrame, rows, n_per_type: int, seed: int, exclude=None):
    """Inject non-overlapping synthetic faults into a copy of `base` within `rows`.

    Returns (faulty table, truth mask, fault list). Magnitudes and durations are SYNTHETIC
    choices documented in docs/methods.md.
    """
    rng = np.random.default_rng(seed)
    x = base.copy()
    truth = pd.DataFrame(False, index=base.index, columns=base.columns)
    busy = pd.DataFrame(False, index=base.index, columns=base.columns)
    if exclude is not None:
        busy |= exclude
    pos = np.where(np.asarray(rows, bool))[0]
    faults = []
    cols = list(base.columns)
    for ftype in FAULT_TYPES:
        made = 0
        tries = 0
        while made < n_per_type and tries < 5000:
            tries += 1
            c = cols[rng.integers(len(cols))]
            dur = {"spike": 1, "stuck": int(rng.integers(8, 25)), "offset": int(rng.integers(24, 73)),
                   "drift": int(rng.integers(72, 169)), "copy": int(rng.integers(24, 73)),
                   "zero": int(rng.integers(6, 13))}[ftype]
            i0 = int(pos[rng.integers(len(pos) - dur - 48)]) + 24
            sl = slice(i0, i0 + dur)
            win = slice(i0 - 24, i0 + dur + 24)
            if busy[c].iloc[win].any() or base[c].iloc[sl].isna().any() or base[c].iloc[i0 - 1:i0].isna().any():
                continue
            seg = base[c].iloc[sl].to_numpy(dtype=float)
            if ftype == "spike":
                new = seg * float(rng.uniform(3, 6)) + float(rng.uniform(30, 80))
            elif ftype == "stuck":
                new = np.full(dur, base[c].iloc[i0 - 1])
            elif ftype == "offset":
                new = seg + float(rng.uniform(20, 40))
            elif ftype == "drift":
                new = seg + np.linspace(0, float(rng.uniform(30, 60)), dur)
            elif ftype == "copy":
                o = cols[(cols.index(c) + 1 + int(rng.integers(len(cols) - 1))) % len(cols)]
                new = base[o].iloc[sl].to_numpy(dtype=float)
                if np.isnan(new).any() or np.allclose(new, seg):
                    continue
            else:  # zero
                new = np.zeros(dur)
            x.iloc[sl, cols.index(c)] = new
            truth.iloc[sl, cols.index(c)] = True
            busy.iloc[win, cols.index(c)] = True
            faults.append({"type": ftype, "series": c, "start": base.index[i0], "end": base.index[i0 + dur - 1],
                           "length": dur})
            made += 1
    return x, truth, pd.DataFrame(faults)


def score_faults(mask: pd.DataFrame, truth: pd.DataFrame, faults: pd.DataFrame, rows) -> tuple[pd.DataFrame, dict]:
    per = evaluate.delays_to_flags(mask, faults)
    by = per.groupby("type").agg(n=("detected", "size"), detected=("detected", "sum"),
                                 median_delay=("delay", "median")).reset_index()
    by["recall"] = by["detected"] / by["n"]
    r = np.asarray(rows, bool)
    cells = evaluate.confusion(mask[r].to_numpy(), truth[r].to_numpy())
    return by, cells


# ------------------------------------------------------------------ episodes

def load_events(path=None) -> pd.DataFrame:
    p = path or (config.DATA / "events_air.csv")
    ev = pd.read_csv(p, comment="#")
    ev["start"] = pd.to_datetime(ev["start_date"]) + H          # first hour of the start day
    ev["end"] = pd.to_datetime(ev["end_date"]) + pd.Timedelta(days=1)  # last hour (24:00) of the end day
    return ev


def episode_series(archive: pd.DataFrame) -> pd.Series:
    return archive.median(axis=1, skipna=True)


def episode_rule(archive: pd.DataFrame, level: float = 55.0, min_regions: int = 3) -> pd.Series:
    """NEA 1-hr PM2.5 Band II or above (> 55 ug/m3) in at least `min_regions` regions."""
    return (archive > level).sum(axis=1) >= min_regions


def log_ratio(archive: pd.DataFrame, window: int = 720) -> pd.Series:
    """log1p(regional median) minus log1p of its trailing `window`-hour median (causal)."""
    m = episode_series(archive)
    base = m.rolling(window, min_periods=window // 4).median().shift(1)
    return np.log1p(m) - np.log1p(base)


def cusum_1sided(z: pd.Series, k: float, h: float) -> pd.Series:
    """S_t = max(0, S_{t-1} + z_t - k); alarm while S_t > h. NaN steps leave S unchanged."""
    zv = z.to_numpy(dtype=float)
    s = 0.0
    out = np.zeros(len(zv), bool)
    for i, v in enumerate(zv):
        if not np.isnan(v):
            s = max(0.0, s + v - k)
        out[i] = s > h
    return pd.Series(out, index=z.index)


def episode_cusum(archive: pd.DataFrame, k: float, h: float, window: int = 720) -> pd.Series:
    """One-sided CUSUM of the log ratio of the regional median to its trailing 30-day median."""
    return cusum_1sided(log_ratio(archive, window), k, h)


EPISODE_GRID = {"k": [0.3, 0.5, 0.7, 1.0], "h": [2.0, 4.0, 8.0, 16.0, 32.0]}
EVENT_PRE = pd.Timedelta(hours=72)


def tune_episode(archive, events, train_rows):
    """Training-period choice: highest event recall, then fewest false alarms per year, then the
    shortest median delay (an operational criterion: catch every episode, bother staff least)."""
    tr = np.asarray(train_rows, bool)
    ev = events[events["period"] == "train"]
    yrs = years_in(archive.index[tr])
    grid = []
    for k in EPISODE_GRID["k"]:
        for h in EPISODE_GRID["h"]:
            al = episode_cusum(archive, k, h)[tr]
            _, s, _ = evaluate.match_events(al, ev, pre=EVENT_PRE)
            grid.append({"k": k, "h": h, **s, "false_alarms_per_year": s["false_alarm_episodes"] / yrs})
    g = pd.DataFrame(grid)
    best = g.sort_values(["recall", "false_alarms_per_year", "median_delay"],
                         ascending=[False, True, True]).iloc[0]
    return {"k": float(best["k"]), "h": float(best["h"])}, g


def years_in(index: pd.Index) -> float:
    return (index.max() - index.min()) / pd.Timedelta(days=365.25)


# ------------------------------------------------------------------ PSI internal consistency

STEP = {"co_eight_hour_max": 0.01}   # published resolution; 1 ug/m3 for the others


def precision_changes(psi_long: pd.DataFrame, metrics, min_jump: float = 0.5) -> list[dict]:
    """Months in which the share of whole-number values of a metric jumps by more than `min_jump`
    against the previous three months (a change of published precision)."""
    out = []
    for m in metrics:
        s = psi_long[psi_long["metric"] == m].drop_duplicates(["timestamp", "region"]).set_index("timestamp")["value"]
        if not len(s):
            continue
        whole = (np.abs(s - np.round(s)) < 1e-9).astype(float)
        share = whole.groupby(s.index.to_period("M")).mean()
        prev = share.shift(1).rolling(3, min_periods=3).mean()
        jump = share - prev
        for per, j in jump[jump.abs() > min_jump].items():
            out.append({"metric": m, "month": str(per), "whole_number_share_before": float(prev[per]),
                        "whole_number_share": float(share[per])})
    return out


def psi_consistency(psi_long: pd.DataFrame, pm25_feed: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Internal consistency of the published PSI table.

    1. Sub-index vs concentration: the published sub-index I (rounded) implies a concentration
       interval [inv(I - 0.5), inv(I + 0.5)]; the published concentration c (rounded to its step)
       stands for [c - step/2, c + step/2]. The pair is consistent if the two intervals overlap.
    2. The published PSI should equal the largest published sub-index.
    3. The published 24-h PM2.5 should match the mean of the last 24 hourly real-time values.
    """
    d = psi_long.drop_duplicates(["timestamp", "metric", "region"])
    w = d.pivot_table(index=["timestamp", "region"], columns="metric", values="value", aggfunc="first")
    rows = []
    flags = []
    changes = precision_changes(d, list(psi.SUB_INDEX_OF) + list(psi.SUB_INDEX_OF.values()))
    for conc, sub in psi.SUB_INDEX_OF.items():
        if conc not in w or sub not in w:
            continue
        x = w[[conc, sub]].dropna()
        x = x[x.index.get_level_values(1) != "national"]
        step = STEP.get(conc, 1.0)
        xb = np.asarray(psi.CONC_BREAKS[conc], float)
        ib = np.asarray(psi.PSI_BREAKS[: len(xb)], float)
        i_pub = x[sub].to_numpy()
        c_pub = x[conc].to_numpy()
        lo = np.interp(i_pub - 0.5, ib, xb)
        hi = np.interp(i_pub + 0.5, ib, xb)
        gap = np.maximum(0.0, np.maximum(lo - (c_pub + step / 2), (c_pub - step / 2) - hi))
        consistent = gap <= 1e-9
        yrs = x.index.get_level_values(0)
        periods = [("all", np.ones(len(x), bool))]
        for ch in changes:
            if ch["metric"] == conc:
                t = pd.Period(ch["month"]).start_time
                periods = [(f"before {ch['month']}", yrs < t), (f"from {ch['month']}", yrs >= t)]
                break
        for name, sel in periods:
            rows.append({"check": f"{sub} vs published {conc}", "period": name, "n": int(sel.sum()),
                         "consistent_within_rounding": int((consistent & sel).sum()),
                         "consistent_share": float((consistent & sel).sum() / max(sel.sum(), 1)),
                         "gap_over_1_step": int(((gap > step) & sel).sum()),
                         "max_gap": float(gap[sel].max()) if sel.any() else float("nan")})
        bad = ~consistent
        # after a detected precision change the per-row check is meaningless; log the change once
        for ch in changes:
            if ch["metric"] == conc:
                t = pd.Period(ch["month"]).start_time
                bad = bad & (yrs < t)
                flags.append(qaflags._records("feed_psi", "*", [t], "PRECISION", ch["whole_number_share"],
                                              ch["whole_number_share_before"], 0.5,
                                              f"{conc}: share of whole-number values jumped; per-row "
                                              f"{sub} checks suspended from this month"))
                break
        if bad.any():
            b = x[bad]
            flags.append(qaflags._records("feed_psi", b.index.get_level_values(1), b.index.get_level_values(0),
                                          "SUBINDEX", b[sub].values, c_pub[bad], gap[bad],
                                          f"published {conc} outside the interval implied by {sub}"))
    subs = [s for s in psi.SUB_INDEX_OF.values() if s in w]
    if "psi_twenty_four_hourly" in w:
        x = w[["psi_twenty_four_hourly"] + subs].dropna(subset=["psi_twenty_four_hourly"])
        mx = x[subs].max(axis=1)
        bad = (x["psi_twenty_four_hourly"] - mx).abs() > 0.5
        nat = x.index.get_level_values(1) == "national"
        for name, sel in (("regions", ~nat), ("national", nat)):
            bt = pd.Series(bad.to_numpy() & sel, index=x.index)
            ts_bad = x.index.get_level_values(0)[bt.to_numpy()]
            rows.append({"check": "PSI vs max sub-index", "period": name, "n": int(sel.sum()),
                         "inconsistent": int(bt.sum()), "consistent_share": float(1 - bt.sum() / max(sel.sum(), 1)),
                         "first": ts_bad.min() if len(ts_bad) else None, "last": ts_bad.max() if len(ts_bad) else None,
                         "median_psi_minus_max_sub": float(np.median((x["psi_twenty_four_hourly"] - mx)[bt]))
                         if bt.any() else float("nan")})
        if bad.any():
            b = x[bad]
            flags.append(qaflags._records("feed_psi", b.index.get_level_values(1), b.index.get_level_values(0),
                                          "PSI_MAX", b["psi_twenty_four_hourly"].values, mx[bad].values, 0.5, ""))
    if "pm25_twenty_four_hourly" in w and len(pm25_feed):
        pub = w["pm25_twenty_four_hourly"].unstack("region")
        hourly_mean = pm25_feed.rolling(24, min_periods=24).mean()
        common = pub.index.intersection(hourly_mean.index)
        cols = [c for c in config.REGIONS if c in pub.columns]
        p = pub.loc[common, cols]
        m = hourly_mean.loc[common, cols]
        diff = (p - m)
        ok = diff.notna()
        bad = (diff.abs() > 5) & ok
        rows.append({"check": "24-h PM2.5 vs mean of last 24 hourly values (|diff| > 5)", "period": "all",
                     "n": int(ok.sum().sum()), "inconsistent": int(bad.sum().sum()),
                     "consistent_share": float(1 - bad.sum().sum() / max(ok.sum().sum(), 1)),
                     "median_abs_diff": float(np.nanmedian(diff.abs().to_numpy()))})
        if bad.any().any():
            st = diff.where(bad).stack().dropna()
            flags.append(qaflags._records("feed_psi", st.index.get_level_values(1), st.index.get_level_values(0),
                                          "AVG24", p.stack().reindex(st.index).values,
                                          m.stack().reindex(st.index).values, 5.0,
                                          "published 24-h PM2.5 vs mean of last 24 hourly values"))
    return {"checks": rows, "precision_changes": changes}, qaflags.concat(flags)


# ------------------------------------------------------------------ annual statistics validation

def annual_validation(archive: pd.DataFrame) -> pd.DataFrame:
    """Annual mean PM2.5 from the regional archive vs NEA's published annual mean (station network)."""
    pub = pd.read_csv(air.archive_path("annual_pm25_mean"))
    pub.columns = ["year", "nea_annual_mean"]
    # calendar-year mean of hour-ending values; years with < 90% of hours are skipped
    reg = archive.copy()
    reg["year"] = (reg.index - H).year
    cover = reg.groupby("year").size() / reg.groupby("year").size().max()
    mean_all = reg.groupby("year")[list(config.REGIONS)].mean().mean(axis=1)
    out = pd.DataFrame({"year": mean_all.index, "computed_mean_of_regions": mean_all.values,
                        "hour_coverage": cover.reindex(mean_all.index).values})
    out = out.merge(pub, on="year", how="inner")
    out = out[out["hour_coverage"] >= 0.9]
    out["difference"] = out["computed_mean_of_regions"] - out["nea_annual_mean"]
    return out


def duplicate_rows_in_annual() -> dict:
    res = {}
    for name in ("annual_pm25_mean", "annual_no2_mean", "annual_so2_max24h", "annual_pm10_p99_24h",
                 "annual_o3_max8h", "annual_co_max8h"):
        d = pd.read_csv(air.archive_path(name))
        res[name] = {"rows": int(len(d)), "exact_duplicate_rows": int(d.duplicated().sum()),
                     "years": int(d.iloc[:, 0].nunique())}
    return res


def to_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (pd.Timestamp,)):
            return o.isoformat()
        if isinstance(o, float) and np.isnan(o):
            return None
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=conv, allow_nan=False) + "\n", encoding="utf-8")
