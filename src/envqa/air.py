"""Load NEA air-quality data from the two public channels.

Channel 1, the archive: data.gov.sg "Historical 1-hr PM2.5" and "Historical 24-hr PSI" CSV files
(one row per hour, five regions, day-first timestamps, hour-ending).
Channel 2, the real-time feed: the v1 API `pm25` and `psi` endpoints, one JSON document per day plus
the 00:00 reading fetched separately (see fetch.fetch_v1).

All timestamps are Singapore time (UTC+8) and returned tz-naive. Values are hour-ending: the
reading stamped 13:00 covers 12:00-13:00.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

ARCHIVE_FORMAT = "%d/%m/%Y %H:%M"


def read_archive_raw(path: Path | str) -> pd.DataFrame:
    """The archive CSV exactly as published: every column as text, original row order kept."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw = raw.rename(columns={raw.columns[0]: "timestamp_text"})
    raw.insert(0, "row", np.arange(len(raw)))
    return raw


def parse_archive_timestamps(text: pd.Series) -> pd.Series:
    """Parse day-first archive timestamps; anything else becomes NaT (and is flagged by QA)."""
    return pd.to_datetime(text, format=ARCHIVE_FORMAT, errors="coerce")


def archive_path(name: str) -> Path:
    return config.CACHE / "datagov_datasets" / f"{name}.csv"


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace({"": np.nan, "-": np.nan}), errors="coerce").astype(float)


def api_items(endpoint: str, start: str, end: str):
    """Yield (day, midnight_flag, item) for every cached v1 item between start and end."""
    root = config.CACHE / "datagov_v1" / endpoint
    d0, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    d = d0
    while d <= d1:
        for midnight in (True, False):
            suffix = "T0000" if midnight else ""
            p = root / f"{d.year}" / f"{d.isoformat()}{suffix}.json.gz"
            if p.exists():
                with gzip.open(p, "rb") as f:
                    js = json.loads(f.read().decode("utf-8"))
                for it in js.get("items", []):
                    yield d, midnight, it
        d += dt.timedelta(days=1)


def load_api_long(endpoint: str, start: str = config.API_START, end: str = config.API_END) -> pd.DataFrame:
    """All readings of a v1 endpoint as a long table.

    Columns: timestamp, update_timestamp, metric, region, value, query ('date' or 'date_time').
    Exact duplicates (the same item returned by two queries) are kept here and removed by QA.
    """
    rows = []
    for day, midnight, it in api_items(endpoint, start, end):
        ts = it.get("timestamp")
        up = it.get("update_timestamp")
        for metric, regs in (it.get("readings") or {}).items():
            for region, v in regs.items():
                rows.append((ts, up, metric, region, v, "date_time" if midnight else "date"))
    df = pd.DataFrame(rows, columns=["timestamp", "update_timestamp", "metric", "region", "value", "query"])
    for c in ("timestamp", "update_timestamp"):
        t = pd.to_datetime(df[c], utc=True, errors="coerce")
        df[c] = t.dt.tz_convert(config.SGT).dt.tz_localize(None)
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype(float)
    return df


def api_wide(long: pd.DataFrame, metric: str, regions=config.REGIONS) -> pd.DataFrame:
    """One metric as an hourly table (index timestamp, one column per region); first value wins."""
    sub = long[long["metric"] == metric].drop_duplicates(["timestamp", "region"])
    w = sub.pivot(index="timestamp", columns="region", values="value")
    cols = [r for r in regions if r in w.columns]
    return w[cols].sort_index()


def hourly_index(start: str, end: str) -> pd.DatetimeIndex:
    """Hour-ending index from start 01:00 to the 00:00 that closes the end day."""
    return pd.date_range(pd.Timestamp(start) + pd.Timedelta(hours=1),
                         pd.Timestamp(end) + pd.Timedelta(days=1), freq="h")
