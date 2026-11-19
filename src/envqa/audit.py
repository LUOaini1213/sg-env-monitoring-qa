"""Audit log: one row per flag raised by any rule or detector, never edited in place.

Columns: flag_id, dataset, stage, method, rule_version, series, timestamp, code, value, reference,
threshold, action, detail. `action` says what the pipeline did with the flagged value:
repaired (timestamp fixed from its neighbours), excluded (unusable row), review (kept, flagged for a
person to look at) or recorded (informational, e.g. a missing value).
"""
from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd

from .qaflags import FLAG_COLUMNS, RULE_VERSION

ACTIONS = {
    "TS_REPAIRED": "repaired", "TS_UNPARSEABLE": "excluded", "TS_DUPLICATE": "review", "TS_ORDER": "review",
    "TS_GAP": "recorded", "TS_BACKWARD": "review", "MISSING": "recorded", "FEED_STALE": "excluded",
    "FEED_LATE": "recorded",
}
COLUMNS = ["flag_id", "dataset", "stage", "method", "rule_version", "series", "timestamp", "code", "value",
           "reference", "threshold", "action", "detail"]


class AuditLog:
    def __init__(self):
        self._parts: list[pd.DataFrame] = []

    def add(self, flags: pd.DataFrame, method: str, stage: str) -> None:
        if flags is None or not len(flags):
            return
        f = flags[FLAG_COLUMNS].copy()
        f["method"] = method
        f["stage"] = stage
        f["rule_version"] = RULE_VERSION
        f["action"] = f["code"].map(ACTIONS).fillna("review")
        self._parts.append(f)

    def frame(self) -> pd.DataFrame:
        if not self._parts:
            return pd.DataFrame(columns=COLUMNS)
        df = pd.concat(self._parts, ignore_index=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values(["dataset", "timestamp", "series", "code", "method"], kind="stable",
                            na_position="first").reset_index(drop=True)
        df.insert(0, "flag_id", range(1, len(df) + 1))
        return df[COLUMNS]

    def write(self, path: Path) -> pd.DataFrame:
        df = self.frame()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # mtime=0 keeps the gzip bytes identical between runs with identical content
        with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            gz.write(df.to_csv(index=False, lineterminator="\n", float_format="%.6g").encode("utf-8"))
        return df

    def summary(self) -> dict:
        df = self.frame()
        if not len(df):
            return {"flags": 0}
        g = df.groupby(["dataset", "stage", "method", "code"]).size().reset_index(name="n")
        return {"flags": int(len(df)), "by": g.to_dict(orient="records"),
                "actions": df["action"].value_counts().to_dict()}


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip", parse_dates=["timestamp"])
