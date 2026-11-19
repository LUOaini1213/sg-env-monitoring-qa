"""Parser for NOAA Integrated Surface Database (ISD) records, as far as this project needs them.

Field positions follow the "Federal Climate Complex Data Documentation for Integrated Surface Data"
(isd-format-document.pdf, NCEI). Positions below are 1-based as in that document.

Mandatory section: 16-23 date, 24-27 time (UTC), 42-46 report type, 61-63 wind direction,
64 its quality, 65 wind type, 66-69 wind speed (m/s x 10), 70 its quality, 71-75 ceiling height (m;
22000 = unlimited, 99999 = missing), 76 its quality, 78 CAVOK, 88-92 air temperature (degC x 10),
93 its quality.
Additional section: GA1-GA6 sky-cover layers (coverage code, quality, base height, quality, cloud
type, quality = 2+1+6+1+2+1 characters) and GF1 sky condition (total coverage code first).
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

GOOD_Q = set("01459AUPRM")   # quality codes accepted (passed checks, or 9 = passed gross limits if present)

# GA/GF coverage code -> tenths of sky covered (ISD code table: 02 = 2/10-3/10 or FEW, 04 = 5/10 or SCT,
# 07 = 9/10 or more but not 10/10 or BKN, 08 = 10/10 or OVC). Ranges are represented by their upper end.
COVER_TENTHS = {0: 0, 1: 1, 2: 3, 3: 4, 4: 5, 5: 6, 6: 8, 7: 9, 8: 10, 9: 10}

GA_RE = re.compile(r"GA([1-6])(\d{2})(.)([+-]\d{5})(.)(\d{2})(.)")
GF_RE = re.compile(r"GF1(\d{2})(\d{2})(.)(\d{2})(.)")


def _int(s: str, missing: str) -> float:
    return np.nan if s == missing else float(int(s))


def parse_line(line: str) -> dict:
    """One ISD record -> dict of the fields used here (np.nan when missing or failed QC)."""
    d = {}
    d["time_utc"] = pd.Timestamp(f"{line[15:19]}-{line[19:21]}-{line[21:23]} {line[23:25]}:{line[25:27]}")
    d["report_type"] = line[41:46].strip()
    wd, wdq, wtype = line[60:63], line[63], line[64]
    ws, wsq = line[65:69], line[69]
    d["wind_type"] = wtype
    d["wind_dir"] = _int(wd, "999") if wdq in GOOD_Q else np.nan
    d["wind_speed"] = (_int(ws, "9999") / 10.0) if wsq in GOOD_Q else np.nan
    if wtype == "C":   # calm: speed 0, direction undefined
        d["wind_dir"] = np.nan
    ceil, ceilq = line[70:75], line[75]
    d["ceiling_m"] = _int(ceil, "99999") if ceilq in GOOD_Q else np.nan
    d["cavok"] = line[77]
    t, tq = line[87:92], line[92]
    d["temp_c"] = (_int(t, "+9999") / 10.0) if tq in GOOD_Q else np.nan
    add = line[105:].split("REM", 1)[0]   # additional data only; the remarks hold free text
    layers = []
    for m in GA_RE.finditer(add):
        cov, covq, base, baseq = int(m.group(2)), m.group(3), m.group(4), m.group(5)
        if cov == 99 or covq not in GOOD_Q:
            continue
        h = np.nan if base == "+99999" or baseq not in GOOD_Q else float(int(base))
        layers.append((cov, h))
    d["layers"] = layers
    g = GF_RE.search(add)
    d["gf_total"] = np.nan
    if g and g.group(1) != "99" and g.group(3) in GOOD_Q:
        d["gf_total"] = float(int(g.group(1)))
    return d


def total_cover_code(rec: dict) -> float:
    """Total sky cover code: GF1 if reported, else the largest layer code (METAR summation rule:
    each layer's amount includes the layers below it). CAVOK or no layers in a METAR -> 0."""
    if not np.isnan(rec["gf_total"]):
        return rec["gf_total"]
    codes = [c for c, _ in rec["layers"] if c <= 9]
    if codes:
        return float(max(codes))
    if rec["report_type"] in ("FM-15", "FM-16"):
        # a METAR without cloud groups reports CAVOK, NSC or NCD: no significant cloud (assumption)
        return 0.0
    return np.nan


def ceiling_from_layers(rec: dict) -> float:
    """Lowest layer base with coverage code 5-8 (5/8 or more of the sky), metres; inf if none."""
    hs = [h for c, h in rec["layers"] if 5 <= c <= 8 and not np.isnan(h)]
    return float(min(hs)) if hs else np.inf


def read_isd(path: Path | str) -> pd.DataFrame:
    """All records of one ISD file as a DataFrame (one row per record, UTC times)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="ascii", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if len(line) < 105:
                continue
            r = parse_line(line)
            r["cover_code"] = total_cover_code(r)
            r["ceiling_layers_m"] = ceiling_from_layers(r)
            r["n_layers"] = len(r["layers"])
            del r["layers"]
            rows.append(r)
    return pd.DataFrame(rows)


def hourly_metar(df: pd.DataFrame, tz_offset_h: int = 8) -> pd.DataFrame:
    """Top-of-hour METAR (FM-15) records, one per hour, indexed by local (UTC+8) time."""
    m = df[(df["report_type"] == "FM-15") & (df["time_utc"].dt.minute == 0)].copy()
    m = m.drop_duplicates("time_utc", keep="first")
    m.index = m["time_utc"] + pd.Timedelta(hours=tz_offset_h)
    m.index.name = "time_local"
    m["cover_tenths"] = m["cover_code"].map(lambda c: COVER_TENTHS.get(int(c), np.nan) if not np.isnan(c) else np.nan)
    return m
