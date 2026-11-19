"""Turner's method (EPA-454/R-99-005 Tables 6-4 to 6-6) and solar position, checked by hand."""
import numpy as np
import pandas as pd
import pytest

from envqa import solar, stability as S


def test_knots_rounding():
    # 1 knot = 0.514444 m/s: 2.9 m/s = 5.64 kt -> 6 ; 1.0 m/s = 1.94 -> 2 ; 0.25 m/s = 0.49 -> 0
    assert S.knots(2.9) == 6
    assert S.knots(1.0) == 2
    assert S.knots(0.25) == 0
    assert S.knots(6.2) == 12


def test_insolation_class_limits():
    # Table 6-5: > 60 strong (4), > 35 moderate (3), > 15 slight (2), otherwise 1
    assert [S.insolation_class(a) for a in (61, 60, 36, 35, 16, 15, 5)] == [4, 3, 3, 2, 2, 1, 1]


def test_net_radiation_index_steps():
    # rule 1: overcast (10/10) with ceiling below 7000 ft -> 0, day or night
    assert S.net_radiation_index(False, 10, 5000, 70) == 0
    assert S.net_radiation_index(True, 10, 5000, -10) == 0
    # night: <= 4/10 -> -2, more -> -1
    assert S.net_radiation_index(True, 4, np.inf, -10) == -2
    assert S.net_radiation_index(True, 5, np.inf, -10) == -1
    # day, cover <= 5/10: insolation class unchanged (altitude 70 -> 4)
    assert S.net_radiation_index(False, 5, 3000, 70) == 4
    # day, cover > 5/10: ceiling < 7000 ft -> minus 2 ; 7000-16000 -> minus 1 ; >= 16000 -> unchanged
    assert S.net_radiation_index(False, 9, 5000, 70) == 2
    assert S.net_radiation_index(False, 9, 10000, 70) == 3
    assert S.net_radiation_index(False, 9, 20000, 70) == 4
    # 10/10 with a high ceiling: minus 1 for the ceiling band (if any) and minus 1 for overcast
    assert S.net_radiation_index(False, 10, 10000, 70) == 2
    assert S.net_radiation_index(False, 10, 20000, 70) == 3
    # never below 1 in daytime
    assert S.net_radiation_index(False, 9, 5000, 20) == 1


def test_turner_table_cells():
    # rows by whole knots, columns NRI 4 3 2 1 0 -1 -2 (Table 6-4)
    assert S.turner_class(0.3, 4) == 1          # 0-1 kt, strong sun -> A
    assert S.turner_class(1.5, 2) == 2          # 3 kt, NRI 2 -> B
    assert S.turner_class(2.5, 1) == 4          # 5 kt, NRI 1 -> D
    assert S.turner_class(3.1, 4) == 2          # 6 kt, NRI 4 -> B
    assert S.turner_class(3.6, -2) == 5         # 7 kt, NRI -2 -> E
    assert S.turner_class(5.2, 3) == 3          # 10 kt, NRI 3 -> C
    assert S.turner_class(5.7, -2) == 4         # 11 kt, NRI -2 -> D
    assert S.turner_class(7.0, 3) == 4          # 14 kt, NRI 3 -> D
    assert S.turner_class(1.0, -1) == 6         # 2 kt, NRI -1 -> F
    # G (7) merged into F (6) unless asked otherwise
    assert S.turner_class(0.5, -2) == 6
    assert S.turner_class(0.5, -2, merge_g=False) == 7


def test_classify_vectorised_and_missing():
    out = S.classify([2.5, np.nan, 1.0], [False, False, True], [3, 3, 9], [np.inf, np.inf, 3000], [50, 50, -20])
    # day, 5 kt, altitude 50 -> class 3 (moderate), cover 3/10 -> NRI 3 -> B (2)
    assert out[0] == 2
    assert np.isnan(out[1])
    # night, cover 9/10 -> NRI -1, 2 kt -> F (6)
    assert out[2] == 6


def test_solar_noon_elevation_singapore():
    # noon elevation = 90 - |lat - declination|. June solstice decl ~ +23.44:
    # 90 - (23.44 - 1.264) = 67.8 deg ; December solstice ~ -23.44: 90 - (1.264 + 23.44) = 65.3 deg
    lat, lon = 1.264, 103.67
    days = pd.DatetimeIndex(["2024-06-21", "2024-12-21"])
    # solar noon in UTC is about 12:00 - 4 min * 103.67 = 05:05 UTC; scan for the maximum
    best = []
    for d in days:
        t = pd.date_range(d + pd.Timedelta(hours=4), d + pd.Timedelta(hours=6), freq="1min")
        best.append(float(np.max(solar.elevation_deg(t, lat, lon))))
    assert best[0] == pytest.approx(67.8, abs=0.5)
    assert best[1] == pytest.approx(65.3, abs=0.5)


def test_sunrise_sunset_singapore():
    # Singapore sunrise is about 07:00 and sunset about 19:10 local time (UTC+8) all year
    r, s = solar.sunrise_sunset_utc(pd.DatetimeIndex(["2024-03-20"]), 1.264, 103.67)
    rl = r[0] + pd.Timedelta(hours=8)
    sl = s[0] + pd.Timedelta(hours=8)
    assert rl.date() == pd.Timestamp("2024-03-20").date()
    assert abs((rl - pd.Timestamp("2024-03-20 07:05")).total_seconds()) < 20 * 60
    assert abs((sl - pd.Timestamp("2024-03-20 19:12")).total_seconds()) < 20 * 60
    # the sun is below the horizon at local midnight (16:00 UTC)
    assert float(solar.elevation_deg(pd.DatetimeIndex(["2024-03-20 16:00"]), 1.264, 103.67)[0]) < -60
