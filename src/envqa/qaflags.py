"""Rule-based QA flags for hourly (or minutely) monitoring series.

Every function takes a wide table (index = regular timestamps, one column per series) or the raw
rows of a file, and returns flag records as a DataFrame with the columns of FLAG_COLUMNS. All value
flags are causal: the flag at time t uses only data at or before t, so they can run on a live feed.
Definitions and thresholds are documented in docs/qa_flags.md; a test keeps the two in step.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RULE_VERSION = "qa-1.0"

FLAG_COLUMNS = ["dataset", "series", "timestamp", "code", "value", "reference", "threshold", "detail"]

FLAGS = {
    # code: (short name, meaning)
    "TS_UNPARSEABLE": ("timestamp unparseable", "timestamp text does not match the file's format"),
    "TS_DUPLICATE": ("duplicate timestamp", "the same timestamp occurs on more than one row"),
    "TS_ORDER": ("timestamp out of order", "timestamp is not later than the previous row's"),
    "TS_REPAIRED": ("timestamp repaired", "timestamp replaced by the one implied by its neighbours"),
    "TS_GAP": ("missing timestamp", "an expected timestamp has no row"),
    "TS_BACKWARD": ("clock moved backwards", "a backward jump in a minutely clock (e.g. daylight saving)"),
    "MISSING": ("missing value", "row exists but the value is empty"),
    "RANGE": ("out of range", "value outside the physically possible / instrument range"),
    "RATE": ("rate of change", "absolute change from the previous step exceeds the limit"),
    "FLAT": ("flat line", "the same value repeated for at least N consecutive steps (stuck sensor)"),
    "REGION_DEV": ("inter-region inconsistency", "value departs from the median of the other series"),
    "REGION_COPY": ("copied series", "value identical to another series for at least N consecutive steps"),
    "SUBINDEX": ("sub-index inconsistent", "published sub-index differs from the one recomputed"),
    "PSI_MAX": ("PSI not max sub-index", "published PSI differs from the largest published sub-index"),
    "AVG24": ("24-h mean inconsistent", "published 24-h mean differs from the mean of the hourly values"),
    "PRECISION": ("precision change", "the share of whole-number values of a metric jumped between months"),
    "FEED_STALE": ("stale reading", "a time query returned a reading stamped before the requested time"),
    "FEED_LATE": ("late publication", "reading published more than the allowed delay after its time"),
    "DETECTOR": ("detector flag", "cell flagged by a statistical or machine-learning detector (method column)"),
    "EPISODE_ALARM": ("episode alarm", "hour in which a pollution-episode detector is in alarm"),
}


def _records(dataset, series, ts, code, value, reference, threshold, detail) -> pd.DataFrame:
    n = len(ts)

    def col(v):
        return list(v) if isinstance(v, (list, np.ndarray, pd.Series, pd.Index)) else [v] * n

    return pd.DataFrame({
        "dataset": col(dataset), "series": col(series), "timestamp": list(ts), "code": col(code),
        "value": col(value), "reference": col(reference), "threshold": col(threshold), "detail": col(detail),
    }, columns=FLAG_COLUMNS)


def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=FLAG_COLUMNS)


def concat(frames) -> pd.DataFrame:
    frames = [f for f in frames if f is not None and len(f)]
    return pd.concat(frames, ignore_index=True) if frames else empty()


# ---------------------------------------------------------------- timestamps (raw rows of a file)

def check_timestamps(parsed: pd.Series, step: pd.Timedelta, dataset: str, text: pd.Series | None = None):
    """Flag timestamp problems in file order and repair what the neighbours imply.

    `parsed` holds the parsed timestamp of each row in file order (NaT if unparseable). A row is a
    repair candidate if it is unparseable, a duplicate, or out of order. It is repaired only when
    its two valid neighbours are exactly 2 steps apart, so the missing slot between them is
    unambiguous. Returns (flags, repaired timestamps in file order).
    """
    ts = pd.Series(pd.to_datetime(parsed).values, index=range(len(parsed)))
    txt = text.reset_index(drop=True) if text is not None else ts.astype(str)
    out = []
    bad_parse = ts.isna()
    if bad_parse.any():
        out.append(_records(dataset, "*", [pd.NaT] * int(bad_parse.sum()), "TS_UNPARSEABLE", np.nan, np.nan,
                            np.nan, ["row %d: '%s'" % (i, txt[i]) for i in ts.index[bad_parse]]))
    dup = ts.duplicated(keep=False) & ts.notna()
    if dup.any():
        out.append(_records(dataset, "*", ts[dup], "TS_DUPLICATE", np.nan, np.nan, np.nan,
                            ["row %d" % i for i in ts.index[dup]]))
    prev_max = ts.ffill().cummax().shift(1)
    order = ts.notna() & prev_max.notna() & (ts <= prev_max) & ~dup
    if order.any():
        out.append(_records(dataset, "*", ts[order], "TS_ORDER", np.nan, np.nan, np.nan,
                            ["row %d after %s" % (i, prev_max[i]) for i in ts.index[order]]))
    # repair candidates: unparseable rows, out-of-order rows, and the copy of a duplicate that does
    # not follow its predecessor by exactly one step (the copy that does is kept)
    rep = ts.copy()
    cand = (bad_parse | order).copy()
    for i in ts.index[dup]:
        prv = ts.get(i - 1)
        if prv is None or pd.isna(prv) or ts[i] - prv != step:
            cand[i] = True
    for i in ts.index[cand]:
        prv = rep.get(i - 1)
        nxt = ts.get(i + 1)
        if prv is not None and nxt is not None and pd.notna(prv) and pd.notna(nxt) and nxt - prv == 2 * step:
            new = prv + step
            out.append(_records(dataset, "*", [new], "TS_REPAIRED", np.nan, np.nan, np.nan,
                                ["row %d: '%s' -> %s" % (i, txt[i], new)]))
            rep[i] = new
        else:
            rep[i] = pd.NaT
    good = rep.dropna()
    if len(good):
        full = pd.date_range(good.min(), good.max(), freq=step)
        missing = full.difference(pd.DatetimeIndex(good))
        if len(missing):
            out.append(_records(dataset, "*", missing, "TS_GAP", np.nan, np.nan, np.nan, "no row"))
    return concat(out), rep


def check_backward_clock(ts: pd.Series, dataset: str) -> pd.DataFrame:
    """Backward jumps in a clock that should only move forward (e.g. a DST fall-back)."""
    t = pd.Series(pd.to_datetime(ts).values)
    d = t.diff()
    back = d < pd.Timedelta(0)
    if not back.any():
        return empty()
    return _records(dataset, "*", t[back], "TS_BACKWARD", np.nan, np.nan, np.nan,
                    ["clock moved by %s after %s" % (d[i], t[i - 1]) for i in t.index[back]])


# ---------------------------------------------------------------- value flags (wide tables)

def flag_missing(wide: pd.DataFrame, dataset: str) -> pd.DataFrame:
    out = []
    for c in wide.columns:
        m = wide[c].isna()
        if m.any():
            out.append(_records(dataset, c, wide.index[m], "MISSING", np.nan, np.nan, np.nan, ""))
    return concat(out)


def flag_range(wide: pd.DataFrame, lo: float, hi: float, dataset: str) -> pd.DataFrame:
    out = []
    for c in wide.columns:
        v = wide[c]
        m = (v < lo) | (v > hi)
        if m.any():
            out.append(_records(dataset, c, wide.index[m], "RANGE", v[m].values, np.nan, "[%g, %g]" % (lo, hi), ""))
    return concat(out)


def flag_rate(wide: pd.DataFrame, max_step: float, dataset: str) -> pd.DataFrame:
    """|x_t - x_{t-1}| > max_step between neighbouring rows that both have values.

    The table must be on a regular index (missing steps present as NaN), so neighbouring rows
    are one step apart.
    """
    out = []
    for c in wide.columns:
        v = wide[c]
        prev = v.shift(1)
        d = (v - prev).abs()
        m = (d > max_step) & v.notna() & prev.notna()
        if m.any():
            out.append(_records(dataset, c, wide.index[m], "RATE", v[m].values, prev[m].values, max_step, ""))
    return concat(out)


def run_length_equal(v: pd.Series) -> pd.Series:
    """For each position, how many consecutive values up to and including it are identical."""
    same = (v == v.shift(1)) & v.notna()
    grp = (~same).cumsum()
    return same.groupby(grp).cumsum() + v.notna().astype(int)


def flag_flatline(wide: pd.DataFrame, min_run: int, dataset: str, min_value: float | None = None) -> pd.DataFrame:
    """Flag every value from the point a run of identical values reaches `min_run` (causal)."""
    out = []
    for c in wide.columns:
        v = wide[c]
        rl = run_length_equal(v)
        m = rl >= min_run
        if min_value is not None:
            m &= v >= min_value
        if m.any():
            out.append(_records(dataset, c, wide.index[m], "FLAT", v[m].values, rl[m].values, min_run, "run length"))
    return concat(out)


def others_median(wide: pd.DataFrame) -> pd.DataFrame:
    """For each column, the row-wise median of all other columns."""
    res = {}
    for c in wide.columns:
        res[c] = wide.drop(columns=c).median(axis=1, skipna=True)
    return pd.DataFrame(res, index=wide.index)


def flag_region_deviation(wide: pd.DataFrame, abs_thr: float, rel_thr: float, dataset: str,
                          min_others: int = 3) -> pd.DataFrame:
    """|x - median(others)| > max(abs_thr, rel_thr * median(others)), with >= min_others present."""
    out = []
    med = others_median(wide)
    n_other = wide.notna().sum(axis=1)
    for c in wide.columns:
        v = wide[c]
        ref = med[c]
        n = n_other - v.notna().astype(int)
        thr = np.maximum(abs_thr, rel_thr * ref)
        m = ((v - ref).abs() > thr) & v.notna() & (n >= min_others)
        if m.any():
            out.append(_records(dataset, c, wide.index[m], "REGION_DEV", v[m].values, ref[m].values, thr[m].values, ""))
    return concat(out)


def flag_region_copy(wide: pd.DataFrame, min_run: int, dataset: str) -> pd.DataFrame:
    """Flag a series while it has been exactly equal to another series for >= min_run steps."""
    out = []
    cols = list(wide.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            eq = (wide[a] == wide[b]) & wide[a].notna()
            grp = (~eq).cumsum()
            rl = eq.groupby(grp).cumsum()
            m = rl >= min_run
            if m.any():
                for s, o in ((a, b), (b, a)):
                    out.append(_records(dataset, s, wide.index[m], "REGION_COPY", wide[s][m].values,
                                        wide[o][m].values, min_run,
                                        ["equal to %s for %d steps" % (o, k) for k in rl[m].values]))
    f = concat(out)
    if len(f):
        f = f.drop_duplicates(["series", "timestamp", "code"])
    return f


def flagged_mask(flags: pd.DataFrame, index: pd.Index, columns, codes=None) -> pd.DataFrame:
    """Boolean table (index x columns) of cells carrying any of `codes` (all codes if None)."""
    m = pd.DataFrame(False, index=index, columns=list(columns))
    if flags is None or not len(flags):
        return m
    f = flags if codes is None else flags[flags["code"].isin(codes)]
    f = f[f["series"].isin(m.columns) & f["timestamp"].isin(index)]
    for c, g in f.groupby("series"):
        m.loc[pd.DatetimeIndex(g["timestamp"].unique()), c] = True
    return m
