"""Station weather from the data.gov.sg v1 API (1-minute values) -> hourly series, with QA flags.

Readings: air temperature (degC), relative humidity (%), wind speed (knots, 10-minute mean
reported every minute), wind direction (degrees, 10-minute mean), rainfall (mm per 5 minutes).
Hourly values are hour-ending (minutes 00:01-01:00 form the hour ending 01:00). An hour is
computed only when at least 75% of its expected readings are present (45 of 60 minutes, 9 of 12
five-minute totals), following the completeness convention of US EPA meteorological guidance.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json

import numpy as np
import pandas as pd

from . import config, qaflags
from .stability import KNOT

ENDPOINTS = ("air-temperature", "relative-humidity", "wind-speed", "wind-direction", "rainfall")
EXPECTED_PER_HOUR = {"rainfall": 12}
RANGES = {"air-temperature": (15.0, 40.0), "relative-humidity": (20.0, 100.0), "wind-speed": (0.0, 80.0),
          "wind-direction": (0.0, 360.0), "rainfall": (0.0, 40.0)}   # wind speed in knots, rain mm/5 min


def load_minutes(endpoint: str, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(wide table index=timestamp, columns=station_id; station metadata) from the cache."""
    root = config.CACHE / "datagov_v1" / endpoint
    frames, meta = [], {}
    d, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d <= d1:
        p = root / f"{d.year}" / f"{d.isoformat()}.json.gz"
        if p.exists():
            with gzip.open(p, "rb") as f:
                js = json.loads(f.read().decode("utf-8"))
            for s in js.get("metadata", {}).get("stations", []):
                meta[s["id"]] = (s.get("name"), s["location"]["latitude"], s["location"]["longitude"])
            ts, st, val = [], [], []
            for it in js.get("items", []):
                for r in it.get("readings", []):
                    ts.append(it["timestamp"])
                    st.append(r.get("station_id"))
                    val.append(r.get("value"))   # a few readings carry no value key: kept as missing
            if ts:
                df = pd.DataFrame({"t": ts, "s": st, "v": val})
                frames.append(df)
        d += dt.timedelta(days=1)
    if not frames:
        return pd.DataFrame(), pd.DataFrame(columns=["station_id", "name", "lat", "lon"])
    long = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(long["t"], utc=True).dt.tz_convert(config.SGT).dt.tz_localize(None)
    long["t"] = t
    long["v"] = pd.to_numeric(long["v"], errors="coerce")
    wide = long.drop_duplicates(["t", "s"]).pivot(index="t", columns="s", values="v").sort_index()
    md = pd.DataFrame([(k, *v) for k, v in meta.items()], columns=["station_id", "name", "lat", "lon"])
    return wide, md


def hour_ending(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.ceil("h")


def hourly(endpoint: str, wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly aggregate and the count of readings behind it."""
    he = hour_ending(wide.index)
    expected = EXPECTED_PER_HOUR.get(endpoint, 60)
    counts = wide.notna().groupby(he).sum()
    if endpoint == "wind-direction":
        rad = np.radians(wide)
        s = np.sin(rad).groupby(he).mean()
        c = np.cos(rad).groupby(he).mean()
        agg = (np.degrees(np.arctan2(s, c)) + 360) % 360
    elif endpoint == "rainfall":
        agg = wide.groupby(he).sum(min_count=1)
    else:
        agg = wide.groupby(he).mean()
    if endpoint == "wind-speed":
        agg = agg * KNOT
    agg = agg.where(counts >= 0.75 * expected)
    return agg, counts


def unit_vector_mean_deg(directions_deg) -> float:
    """Mean wind direction by averaging unit vectors (direction only)."""
    r = np.radians(np.asarray(directions_deg, float))
    return float((np.degrees(np.arctan2(np.nanmean(np.sin(r)), np.nanmean(np.cos(r)))) + 360) % 360)


def met_flags(endpoint: str, wide: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Range, stuck-value and inter-station checks on the 1-minute data.

    Stuck: the same value for 6 h (360 readings) or more; wind direction and speed are 10-minute
    means, so a vane or anemometer that stops moving shows up as an exactly repeated value."""
    lo, hi = RANGES[endpoint]
    parts = [qaflags.flag_range(wide, lo, hi, dataset)]
    if endpoint != "rainfall":
        parts.append(qaflags.flag_flatline(wide, 360, dataset))
    if endpoint == "air-temperature":
        parts.append(qaflags.flag_region_deviation(wide, abs_thr=5.0, rel_thr=0.0, dataset=dataset, min_others=5))
    f = qaflags.concat(parts)
    return f
