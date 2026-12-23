"""Scoring of flags and alarms: cell-level confusion counts, alarm episodes, event matching, delay."""
from __future__ import annotations

import numpy as np
import pandas as pd


def confusion(pred, truth) -> dict:
    """Counts and rates for boolean predictions against boolean truth (NaN-free arrays)."""
    p = np.asarray(pred, dtype=bool).ravel()
    t = np.asarray(truth, dtype=bool).ravel()
    tp = int(np.sum(p & t))
    fp = int(np.sum(p & ~t))
    fn = int(np.sum(~p & t))
    tn = int(np.sum(~p & ~t))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    if tp == 0:
        f1 = 0.0 if (tp + fp + fn) else float("nan")
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def f1_gain_interval(pred, base, truth, blocks, n_boot: int = 2000, seed: int = 0,
                     level: float = 0.95) -> dict:
    """F1 of `pred` minus F1 of `base`, with an interval from a paired block bootstrap.

    `blocks` labels each element (day or month); whole blocks are resampled, because neighbouring
    readings and their labels are not independent."""
    p, b, t = (np.asarray(x, dtype=bool).ravel() for x in (pred, base, truth))
    code, _ = pd.factorize(np.asarray(blocks).ravel())
    n = code.max() + 1

    def counts(x):   # per block: 2 tp and 2 tp + fp + fn, so that F1 = sum of the first / sum of the second
        tp = np.bincount(code, weights=x & t, minlength=n)
        return 2 * tp, 2 * tp + np.bincount(code, weights=x ^ t, minlength=n)

    (np_, dp), (nb, db) = counts(p), counts(b)
    i = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    gain = np_[i].sum(1) / dp[i].sum(1) - nb[i].sum(1) / db[i].sum(1)
    lo, hi = np.quantile(gain, [(1 - level) / 2, (1 + level) / 2])
    return {"f1_gain": float(np_.sum() / dp.sum() - nb.sum() / db.sum()), "ci_low": float(lo), "ci_high": float(hi),
            "level": level, "blocks": int(n)}


def runs(mask: pd.Series) -> pd.DataFrame:
    """Consecutive True runs of a boolean series on a regular index: start, end (inclusive), length."""
    m = mask.fillna(False).astype(bool)
    if not m.any():
        return pd.DataFrame(columns=["start", "end", "length"])
    v = m.values
    edges = np.diff(np.concatenate([[0], v.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    idx = m.index
    return pd.DataFrame({"start": idx[starts], "end": idx[ends], "length": ends - starts + 1})


def match_events(alarm: pd.Series, events: pd.DataFrame, pre: pd.Timedelta = pd.Timedelta(0),
                 post: pd.Timedelta = pd.Timedelta(0), unit: pd.Timedelta = pd.Timedelta(hours=1)):
    """Match alarm episodes (runs of True in `alarm`) to labelled events.

    An event (columns event_id, start, end; end inclusive) is detected if an alarm episode overlaps
    its window [start - pre, end + post]. Its delay is the first alarm time inside that window minus
    the event start, in `unit` (negative = alarm before the documented start). An alarm episode that
    overlaps no window is a false alarm. Returns (per-event table, summary dict, episode table).
    """
    ep = runs(alarm)
    ep = ep.assign(true_alarm=False, event_id=None)
    rows = []
    on = alarm.fillna(False).astype(bool)
    for _, e in events.iterrows():
        w0, w1 = e["start"] - pre, e["end"] + post
        hits = on[(on.index >= w0) & (on.index <= w1)]
        first = hits.index[hits.values][0] if hits.any() else pd.NaT
        overl = (ep["start"] <= w1) & (ep["end"] >= w0)
        ep.loc[overl, "true_alarm"] = True
        ep.loc[overl & ep["event_id"].isna(), "event_id"] = e["event_id"]
        rows.append({"event_id": e["event_id"], "start": e["start"], "end": e["end"], "detected": bool(hits.any()),
                     "first_alarm": first,
                     "delay": (first - e["start"]) / unit if pd.notna(first) else float("nan"),
                     "alarm_hours_in_window": int(hits.sum())})
    per = pd.DataFrame(rows, columns=["event_id", "start", "end", "detected", "first_alarm", "delay",
                                      "alarm_hours_in_window"])
    n_ep = len(ep)
    n_false = int((~ep["true_alarm"]).sum()) if n_ep else 0
    det = per["detected"].sum() if len(per) else 0
    summary = {
        "events": int(len(per)), "detected": int(det),
        "recall": det / len(per) if len(per) else float("nan"),
        "alarm_episodes": int(n_ep), "false_alarm_episodes": n_false,
        "precision": (n_ep - n_false) / n_ep if n_ep else float("nan"),
        "median_delay": float(np.nanmedian(per["delay"])) if per["detected"].any() else float("nan"),
    }
    return per, summary, ep


def delays_to_flags(flag_mask: pd.DataFrame, fault_runs: pd.DataFrame, unit=pd.Timedelta(hours=1)) -> pd.DataFrame:
    """For each labelled fault run (series, start, end), hours from its start to the first flag inside it."""
    out = []
    for _, r in fault_runs.iterrows():
        col = flag_mask[r["series"]]
        sel = col[(col.index >= r["start"]) & (col.index <= r["end"])]
        first = sel.index[sel.values][0] if sel.any() else pd.NaT
        out.append({**r.to_dict(), "detected": bool(sel.any()),
                    "delay": (first - r["start"]) / unit if pd.notna(first) else float("nan")})
    return pd.DataFrame(out)


def label_runs(mask: pd.DataFrame) -> pd.DataFrame:
    """Runs of True per column of a boolean table: series, start, end, length."""
    out = []
    for c in mask.columns:
        r = runs(mask[c])
        if len(r):
            r.insert(0, "series", c)
            out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["series", "start", "end", "length"])
