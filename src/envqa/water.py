"""Drinking-water quality monitoring QA and event detection on the GECCO 2018 Industrial Challenge
data (Thueringer Fernwasserversorgung via TH Koeln, Zenodo DOI 10.5281/zenodo.3884398, CC BY 4.0).

One-minute series of water temperature (Tp), chlorine dioxide at two sensors (Cl, Cl_2), pH,
redox potential (Redox), conductivity (Leit), turbidity (Trueb) and two flow rates (Fm, Fm_2).
The EVENT labels were set by the challenge organisers: according to the challenge rules most
events were simulated and imputed into the real series; flow and temperature are operational
data whose changes are not events by themselves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, detectors, evaluate, qaflags

QUALITY = ("Cl", "pH", "Redox", "Leit", "Trueb", "Cl_2")
OPERATIONAL = ("Tp", "Fm", "Fm_2")
SPLIT = pd.Timestamp("2016-09-21 00:00")   # development before, held-out test from here

# plausible sensor ranges for treated drinking water (a-priori, documented in docs/qa_flags.md)
RANGES = {"Tp": (0.0, 30.0), "Cl": (0.0, 1.0), "pH": (6.0, 9.5), "Redox": (200.0, 1000.0),
          "Leit": (50.0, 1000.0), "Trueb": (0.0, 5.0), "Cl_2": (0.0, 1.0), "Fm": (0.0, 5000.0),
          "Fm_2": (0.0, 5000.0)}
RATE_MULTIPLE = 5.0     # rate limit = 5 x the 99.9th percentile of |1-min change| in development data
FLAT_MIN_RUN = 240      # 4 hours of identical one-minute values


def path():
    return config.CACHE / "gecco2018" / "1_gecco2018_water_quality.csv"


def load(p=None) -> pd.DataFrame:
    d = pd.read_csv(p or path(), index_col=0)
    d["Time"] = pd.to_datetime(d["Time"])
    d["EVENT"] = d["EVENT"].astype(str).str.upper().eq("TRUE")
    return d.reset_index(drop=True)


def repair_clock(d: pd.DataFrame):
    """The file's clock is local German time: at the end of daylight saving time (30 Oct 2016)
    it jumps back one hour, so 60 local times repeat. A strictly increasing clock is rebuilt by
    adding the jump to every row after it (equivalent to converting CET rows to CEST)."""
    flags = qaflags.check_backward_clock(d["Time"], "gecco2018")
    t = d["Time"].copy()
    jump = t.diff()
    back = np.where(jump < pd.Timedelta(0))[0]
    for i in back:
        shift = pd.Timedelta(minutes=1) - jump.iloc[i]
        t.iloc[i:] = t.iloc[i:] + shift
    dup = d["Time"].duplicated(keep=False)
    if dup.any():
        flags = qaflags.concat([flags, qaflags._records("gecco2018", "*", d.loc[dup, "Time"], "TS_DUPLICATE",
                                                         np.nan, np.nan, np.nan, "local time repeated after the clock change")])
    out = d.copy()
    out["Time_local"] = d["Time"]
    out["Time"] = t
    gaps = t.diff() > pd.Timedelta(minutes=1)
    if gaps.any():
        flags = qaflags.concat([flags, qaflags._records("gecco2018", "*", t[gaps], "TS_GAP", np.nan, np.nan,
                                                         np.nan, "gap before this row")])
    return out, flags


def rate_limits(d: pd.DataFrame) -> dict:
    dev = d["Time"] < SPLIT
    ok = dev & ~d["EVENT"]
    q = d.loc[ok, list(QUALITY + OPERATIONAL)].diff().abs().quantile(0.999)
    return {c: float(RATE_MULTIPLE * q[c]) for c in q.index}


def resolution(d: pd.DataFrame) -> dict:
    """Smallest typical non-zero step of each variable (10th percentile of |change| > 0) in dev data."""
    dev = d["Time"] < SPLIT
    res = {}
    for c in QUALITY + OPERATIONAL:
        x = d.loc[dev, c].diff().abs()
        x = x[x > 0]
        res[c] = float(x.quantile(0.10)) if len(x) else 1e-6
    return res


def qa_flags(d: pd.DataFrame, limits: dict) -> pd.DataFrame:
    w = d.set_index("Time")[list(QUALITY + OPERATIONAL)]
    parts = [qaflags.flag_missing(w, "gecco2018")]
    for c in w.columns:
        lo, hi = RANGES[c]
        parts.append(qaflags.flag_range(w[[c]], lo, hi, "gecco2018"))
        parts.append(qaflags.flag_rate(w[[c]], limits[c], "gecco2018"))
    parts.append(qaflags.flag_flatline(w[list(QUALITY)], FLAT_MIN_RUN, "gecco2018"))
    return qaflags.concat(parts)


def rule_event_flags(d: pd.DataFrame, flags: pd.DataFrame) -> pd.Series:
    """Baseline event detector: a RANGE or RATE flag on any quality variable."""
    f = flags[flags["code"].isin(["RANGE", "RATE"]) & flags["series"].isin(QUALITY)]
    hit = pd.Series(False, index=d["Time"])
    hit.loc[pd.DatetimeIndex(f["timestamp"].unique())] = True
    return pd.Series(hit.to_numpy(), index=d.index)


def robust_scores(d: pd.DataFrame, res: dict, short: int = 30, long: int = 1440) -> pd.DataFrame:
    """Per quality variable: |x - trailing median of `short` minutes| / robust scale, where the
    scale is 1.4826 x the trailing `long`-minute median absolute deviation, floored at the
    variable's resolution."""
    out = {}
    for c in QUALITY:
        x = d[c]
        med = x.rolling(short, min_periods=short // 3).median().shift(1)
        resid = x - med
        mad = resid.abs().rolling(long, min_periods=long // 4).median().shift(1)
        scale = np.maximum(detectors.MAD_TO_SIGMA * mad, res[c])
        out[c] = (resid / scale).abs()
    return pd.DataFrame(out, index=d.index)


def iforest_features(d: pd.DataFrame, res: dict) -> pd.DataFrame:
    z = robust_scores(d, res)
    feats = {}
    for c in QUALITY:
        feats[f"{c}_z"] = np.log1p(z[c])
        d1 = d[c].diff()
        feats[f"{c}_d1"] = np.sign(d1) * np.log1p(d1.abs() / res[c])
        std10 = d[c].rolling(10, min_periods=5).std()
        feats[f"{c}_s10"] = np.log1p(std10 / res[c])
    return pd.DataFrame(feats, index=d.index)


def event_table(d: pd.DataFrame) -> pd.DataFrame:
    r = evaluate.runs(pd.Series(d["EVENT"].to_numpy(), index=d["Time"]))
    r.insert(0, "event_id", [f"W{i + 1:02d}" for i in range(len(r))])
    return r


def score_detector(pred: pd.Series, d: pd.DataFrame, rows) -> dict:
    """Point-wise confusion (the official GECCO F1) plus event recall, delay and false episodes."""
    r = np.asarray(rows, bool)
    p = pred.fillna(False).astype(bool)
    c = evaluate.confusion(p[r].to_numpy(), d.loc[r, "EVENT"].to_numpy())
    ev = event_table(d.loc[r])
    alarm = pd.Series(p[r].to_numpy(), index=d.loc[r, "Time"])
    per, s, ep = evaluate.match_events(alarm, ev, unit=pd.Timedelta(minutes=1))
    days = (d.loc[r, "Time"].max() - d.loc[r, "Time"].min()) / pd.Timedelta(days=1)
    return {**c, "events": s["events"], "events_detected": s["detected"], "event_recall": s["recall"],
            "median_delay_min": s["median_delay"], "alarm_episodes": s["alarm_episodes"],
            "false_episodes": s["false_alarm_episodes"], "false_episodes_per_day": s["false_alarm_episodes"] / days}, per
