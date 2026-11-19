"""NEA Pollutant Standards Index (PSI) sub-indices.

Breakpoints from NEA, "Computation of the Pollutant Standards Index (PSI)", last updated March 2014
(haze.gov.sg). Each sub-index is a segmented linear function of the concentration; the PSI is the
maximum sub-index. NO2 enters only at or above 1130 ug/m3 (sub-index 200). Ozone above 785 ug/m3
(8-hour) is computed from the 1-hour value by NEA; that branch is not needed for Singapore data and
is not implemented (values above 785 are returned as NaN).
"""
from __future__ import annotations

import numpy as np

PSI_BREAKS = (0, 50, 100, 200, 300, 400, 500)
CONC_BREAKS = {
    "pm25_twenty_four_hourly": (0, 12, 55, 150, 250, 350, 500),   # ug/m3, 24-h mean
    "pm10_twenty_four_hourly": (0, 50, 150, 350, 420, 500, 600),  # ug/m3, 24-h mean
    "so2_twenty_four_hourly": (0, 80, 365, 800, 1600, 2100, 2620),  # ug/m3, 24-h mean
    "co_eight_hour_max": (0, 5.0, 10.0, 17.0, 34.0, 46.0, 57.5),   # mg/m3, 8-h mean
    "o3_eight_hour_max": (0, 118, 157, 235, 785),                  # ug/m3, 8-h mean
}
SUB_INDEX_OF = {
    "pm25_twenty_four_hourly": "pm25_sub_index",
    "pm10_twenty_four_hourly": "pm10_sub_index",
    "so2_twenty_four_hourly": "so2_sub_index",
    "co_eight_hour_max": "co_sub_index",
    "o3_eight_hour_max": "o3_sub_index",
}
# PSI band names (NEA)
BANDS = ((50, "Good"), (100, "Moderate"), (200, "Unhealthy"), (300, "Very unhealthy"), (np.inf, "Hazardous"))
# NEA 1-hr PM2.5 bands (ug/m3), used for the rule-based episode detector
PM25_1H_BANDS = ((55, "Band I (Normal)"), (150, "Band II (Elevated)"), (250, "Band III (High)"),
                 (np.inf, "Band IV (Very High)"))


def sub_index(conc, metric: str):
    """Sub-index for a concentration (scalar or array), unrounded. NaN outside the table."""
    x = np.asarray(conc, dtype=float)
    xb = np.asarray(CONC_BREAKS[metric], dtype=float)
    ib = np.asarray(PSI_BREAKS[: len(xb)], dtype=float)
    out = np.interp(x, xb, ib)
    out = np.where((x < 0) | (x > xb[-1]) | np.isnan(x), np.nan, out)
    return out if out.ndim else float(out)


def round_half_up(v):
    """NEA's worked example rounds 82.56 to 83; use round-half-up, not banker's rounding."""
    return np.floor(np.asarray(v, dtype=float) + 0.5)


def tolerance(conc, metric: str, display_step: float = 1.0):
    """Largest sub-index change caused by the published concentration being rounded.

    The concentration is published rounded to `display_step` (1 ug/m3, or 0.01 mg/m3 for CO), so
    the true value lies within +/- step/2. The sub-index can then differ by slope * step/2, plus
    0.5 for rounding the index itself.
    """
    x = np.asarray(conc, dtype=float)
    xb = np.asarray(CONC_BREAKS[metric], dtype=float)
    ib = np.asarray(PSI_BREAKS[: len(xb)], dtype=float)
    slopes = np.diff(ib) / np.diff(xb)
    seg = np.clip(np.searchsorted(xb, x, side="right") - 1, 0, len(slopes) - 1)
    # at a breakpoint the steeper neighbouring segment applies
    nxt = np.clip(seg + 1, 0, len(slopes) - 1)
    prv = np.clip(seg - 1, 0, len(slopes) - 1)
    s = np.maximum(slopes[seg], np.where(np.isin(x, xb), np.maximum(slopes[nxt], slopes[prv]), 0))
    return s * display_step / 2 + 0.5


def band(psi_value: float) -> str:
    for upper, name in BANDS:
        if psi_value <= upper:
            return name
    return "Hazardous"
