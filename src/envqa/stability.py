"""Pasquill-Gifford stability class by Turner's method.

Tables 6-4 (key to P-G categories by wind speed and net radiation index), 6-5 (insolation class by
solar altitude) and 6-6 (procedure for the net radiation index) of US EPA, "Meteorological
Monitoring Guidance for Regulatory Modeling Applications", EPA-454/R-99-005 (2000). Class numbers
1-7 stand for A-G; for regulatory modelling 7 (G) is merged into 6 (F).
"""
from __future__ import annotations

import numpy as np

KNOT = 0.514444  # m/s
# rows: wind speed classes in whole knots; columns: net radiation index 4, 3, 2, 1, 0, -1, -2
_ROWS = [(0, 1), (2, 3), (4, 5), (6, 6), (7, 7), (8, 9), (10, 10), (11, 11), (12, 10**9)]
TURNER = np.array([
    [1, 1, 2, 3, 4, 6, 7],
    [1, 2, 2, 3, 4, 6, 7],
    [1, 2, 3, 4, 4, 5, 6],
    [2, 2, 3, 4, 4, 5, 6],
    [2, 2, 3, 4, 4, 4, 5],
    [2, 3, 3, 4, 4, 4, 5],
    [3, 3, 4, 4, 4, 4, 5],
    [3, 3, 4, 4, 4, 4, 4],
    [3, 4, 4, 4, 4, 4, 4],
])
NRI_COLUMNS = (4, 3, 2, 1, 0, -1, -2)
LETTERS = "ABCDEFG"


def knots(speed_ms: float) -> int:
    """Wind speed in whole knots, as reported in the observations Turner's table was built for."""
    return int(np.floor(speed_ms / KNOT + 0.5))


def speed_row(speed_ms: float) -> int:
    k = knots(speed_ms)
    for i, (lo, hi) in enumerate(_ROWS):
        if lo <= k <= hi:
            return i
    raise ValueError(speed_ms)


def insolation_class(solar_altitude_deg: float) -> int:
    """Table 6-5: >60 strong (4), >35 moderate (3), >15 slight (2), otherwise weak (1)."""
    a = solar_altitude_deg
    if a > 60:
        return 4
    if a > 35:
        return 3
    if a > 15:
        return 2
    return 1


def net_radiation_index(night: bool, cover_tenths: float, ceiling_ft: float, solar_altitude_deg: float) -> int:
    """Table 6-6. `cover_tenths` is total cloud cover (0-10); `ceiling_ft` may be inf (no ceiling)."""
    if cover_tenths >= 10 and ceiling_ft < 7000:
        return 0
    if night:
        return -2 if cover_tenths <= 4 else -1
    ic = insolation_class(solar_altitude_deg)
    if cover_tenths <= 5:
        return ic
    mod = ic
    if ceiling_ft < 7000:
        mod -= 2
    elif ceiling_ft < 16000:
        mod -= 1
    if cover_tenths >= 10:
        mod -= 1
    return max(mod, 1)


def turner_class(speed_ms: float, nri: int, merge_g: bool = True) -> int:
    """Stability class number 1-6 (or 7 if merge_g is False) from Table 6-4."""
    c = int(TURNER[speed_row(speed_ms), NRI_COLUMNS.index(nri)])
    return 6 if (merge_g and c == 7) else c


def classify(speed_ms, night, cover_tenths, ceiling_ft, solar_altitude_deg) -> np.ndarray:
    """Vectorised wrapper; returns class numbers (NaN where an input is missing)."""
    sp = np.asarray(speed_ms, float)
    out = np.full(sp.shape, np.nan)
    for i in range(sp.size):
        args = (sp.flat[i], np.asarray(cover_tenths, float).flat[i], np.asarray(ceiling_ft, float).flat[i],
                np.asarray(solar_altitude_deg, float).flat[i])
        if np.isnan(args[0]) or np.isnan(args[1]) or np.isnan(args[3]):
            continue
        ceil = args[2] if not np.isnan(args[2]) else np.inf
        nri = net_radiation_index(bool(np.asarray(night).flat[i]), args[1], ceil, args[3])
        out.flat[i] = turner_class(args[0], nri)
    return out
