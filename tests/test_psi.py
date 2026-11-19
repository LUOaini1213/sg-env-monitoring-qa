"""NEA PSI sub-indices (breakpoints from NEA's 'Computation of the PSI', March 2014)."""
import numpy as np
import pandas as pd
import pytest

from envqa import airqa, psi


def test_nea_worked_example():
    # NEA: 24-h PM2.5 of 40 ug/m3 -> 50 + (40 - 12) * 50 / 43 = 82.56 -> reported 83
    assert psi.sub_index(40.0, "pm25_twenty_four_hourly") == pytest.approx(82.5581, abs=1e-4)
    assert float(psi.round_half_up(psi.sub_index(40.0, "pm25_twenty_four_hourly"))) == 83


@pytest.mark.parametrize("metric,conc,index", [
    ("pm25_twenty_four_hourly", 12, 50), ("pm25_twenty_four_hourly", 55, 100),
    ("pm25_twenty_four_hourly", 150, 200), ("pm25_twenty_four_hourly", 250, 300),
    ("pm10_twenty_four_hourly", 50, 50), ("pm10_twenty_four_hourly", 150, 100),
    ("so2_twenty_four_hourly", 80, 50), ("so2_twenty_four_hourly", 365, 100),
    ("co_eight_hour_max", 5.0, 50), ("co_eight_hour_max", 10.0, 100),
    ("o3_eight_hour_max", 118, 50), ("o3_eight_hour_max", 157, 100), ("o3_eight_hour_max", 235, 200),
])
def test_breakpoints(metric, conc, index):
    assert psi.sub_index(conc, metric) == pytest.approx(index)


def test_interpolation_and_limits():
    # SO2 30 ug/m3: 30 * 50 / 80 = 18.75 ; PM10 100: 50 + 50 * 50/100 = 75 ; CO 0.89 mg/m3 -> 8.9
    assert psi.sub_index(30, "so2_twenty_four_hourly") == pytest.approx(18.75)
    assert psi.sub_index(100, "pm10_twenty_four_hourly") == pytest.approx(75.0)
    assert psi.sub_index(0.89, "co_eight_hour_max") == pytest.approx(8.9)
    # outside the table -> NaN
    assert np.isnan(psi.sub_index(-1, "pm25_twenty_four_hourly"))
    assert np.isnan(psi.sub_index(800, "o3_eight_hour_max"))


def test_round_half_up_not_bankers():
    assert list(psi.round_half_up([82.5, 83.5, 7.49])) == [83, 84, 7]


def test_band_names():
    assert psi.band(50) == "Good" and psi.band(51) == "Moderate" and psi.band(101) == "Unhealthy"
    assert psi.band(250) == "Very unhealthy" and psi.band(301) == "Hazardous"


def _long(rows):
    return pd.DataFrame(rows, columns=["timestamp", "update_timestamp", "metric", "region", "value", "query"])


def test_psi_consistency_interval_rule():
    t = pd.Timestamp("2020-01-01 01:00")
    rows = []
    # consistent: 40 ug/m3 published with sub-index 83 (82.56 rounded)
    rows += [(t, t, "pm25_twenty_four_hourly", "north", 40.0, "date"), (t, t, "pm25_sub_index", "north", 83.0, "date")]
    # boundary case from the real feed: 12 ug/m3 SO2 -> 7.5, published 7: intervals overlap -> consistent
    rows += [(t, t, "so2_twenty_four_hourly", "north", 12.0, "date"), (t, t, "so2_sub_index", "north", 7.0, "date")]
    # inconsistent: 40 ug/m3 with sub-index 90, which implies 12 + (89.5..90.5 - 50) * 43/50 = 46.0-46.8 ug/m3
    rows += [(t, t, "pm25_twenty_four_hourly", "south", 40.0, "date"), (t, t, "pm25_sub_index", "south", 90.0, "date")]
    # consistent only because the concentration is rounded: 41 stands for 40.5-41.5, and sub-index 83
    # implies 39.95-40.81, so the intervals overlap between 40.5 and 40.81
    rows += [(t, t, "pm25_twenty_four_hourly", "east", 41.0, "date"), (t, t, "pm25_sub_index", "east", 83.0, "date")]
    # PSI must equal the largest sub-index: north PSI 83 ok, south PSI 85 vs 90 -> flagged
    rows += [(t, t, "psi_twenty_four_hourly", "north", 83.0, "date"), (t, t, "psi_twenty_four_hourly", "south", 85.0, "date")]
    res, flags = airqa.psi_consistency(_long(rows), pd.DataFrame())
    checks = {(c["check"], c["period"]): c for c in res["checks"]}
    pm = checks[("pm25_sub_index vs published pm25_twenty_four_hourly", "all")]
    assert pm["n"] == 3 and pm["consistent_within_rounding"] == 2
    so2 = checks[("so2_sub_index vs published so2_twenty_four_hourly", "all")]
    assert so2["consistent_within_rounding"] == 1
    reg = checks[("PSI vs max sub-index", "regions")]
    assert reg["inconsistent"] == 1
    assert set(flags["code"]) == {"SUBINDEX", "PSI_MAX"}
    assert flags[flags["code"] == "SUBINDEX"]["series"].tolist() == ["south"]


def test_precision_change_detector():
    # four months with decimals, then whole numbers: the jump is found in the fifth month
    t = pd.date_range("2023-07-01", "2023-11-30", freq="D")
    vals = np.where(t < "2023-11-01", 0.63, 1.0)
    long = pd.DataFrame({"timestamp": t, "metric": "co_eight_hour_max", "region": "north", "value": vals})
    ch = airqa.precision_changes(long, ["co_eight_hour_max"])
    assert len(ch) == 1 and ch[0]["month"] == "2023-11"
    assert ch[0]["whole_number_share"] == 1.0 and ch[0]["whole_number_share_before"] == 0.0


def test_zero_concentration_is_a_valid_reading_with_sub_index_zero():
    # added in review 2026-11-19: 0 is the first breakpoint of every table, so it maps to sub-index 0, not NaN
    for metric in psi.CONC_BREAKS:
        assert psi.sub_index(0.0, metric) == 0.0
    assert np.isnan(psi.sub_index(-0.1, "pm25_twenty_four_hourly"))
