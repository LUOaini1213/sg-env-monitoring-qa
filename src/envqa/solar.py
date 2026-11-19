"""Solar position from the NOAA Global Monitoring Laboratory "General Solar Position Calculations"
(Fourier-series equation of time and declination after Spencer, 1971). Accuracy is about 0.5 degree,
ample for Turner's insolation classes (class limits at 15, 35 and 60 degrees of solar altitude).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _gamma(t: pd.DatetimeIndex) -> np.ndarray:
    """Fractional year in radians for UTC times."""
    doy = t.day_of_year.to_numpy()
    hour = t.hour.to_numpy() + t.minute.to_numpy() / 60 + t.second.to_numpy() / 3600
    days_in_year = np.where(t.is_leap_year, 366, 365)
    return 2 * np.pi / days_in_year * (doy - 1 + (hour - 12) / 24)


def eqtime_minutes(g: np.ndarray) -> np.ndarray:
    return 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                     - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))


def declination_rad(g: np.ndarray) -> np.ndarray:
    return (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))


def elevation_deg(t_utc, lat: float, lon: float) -> np.ndarray:
    """Solar elevation angle (degrees above the horizon, no refraction) at UTC times."""
    t = pd.DatetimeIndex(t_utc)
    g = _gamma(t)
    eqt = eqtime_minutes(g)
    decl = declination_rad(g)
    minutes = t.hour.to_numpy() * 60 + t.minute.to_numpy() + t.second.to_numpy() / 60
    tst = minutes + eqt + 4 * lon          # true solar time, minutes (UTC times, timezone 0)
    ha = np.radians(tst / 4 - 180)
    phi = np.radians(lat)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    return 90 - np.degrees(np.arccos(np.clip(cosz, -1, 1)))


def sunrise_sunset_utc(dates, lat: float, lon: float):
    """Sunrise and sunset (UTC timestamps) for calendar dates, zenith 90.833 degrees (NOAA)."""
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    noon = d + pd.Timedelta(hours=12)
    g = _gamma(noon)
    eqt = eqtime_minutes(g)
    decl = declination_rad(g)
    phi = np.radians(lat)
    cos_ha = np.cos(np.radians(90.833)) / (np.cos(phi) * np.cos(decl)) - np.tan(phi) * np.tan(decl)
    ha = np.degrees(np.arccos(np.clip(cos_ha, -1, 1)))
    rise = 720 - 4 * (lon + ha) - eqt
    sett = 720 - 4 * (lon - ha) - eqt
    return (d + pd.to_timedelta(rise, unit="min"), d + pd.to_timedelta(sett, unit="min"))
