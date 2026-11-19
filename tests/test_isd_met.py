"""ISD parsing on synthetic records built from the format document, and hourly weather aggregation."""
import numpy as np
import pandas as pd
import pytest

from envqa import isd, met


def record(report="FM-15", date="20240101", time="0000", wdir="300", wq="1", wtype="N", ws="0015", wsq="1",
           ceil="04572", ceilq="1", cavok="N", temp="+0260", tq="1", add=""):
    """A 105-character mandatory section (positions from the ISD format document) plus additions."""
    m = ("0000" + "486980" + "99999" + date + time + "4" + "+01350" + "+103994" + report + "+0007" + "99999"
         + "V020" + wdir + wq + wtype + ws + wsq + ceil + ceilq + "C" + cavok + "009999" + "1" + "9" + "9"
         + temp + tq + "+0230" + "1" + "99999" + "9")
    assert len(m) == 105
    return m + ("ADD" + add if add else "")


LAYERS = "GA1021+005491999GA2041+045721999GA3071+091441999"


def test_mandatory_fields():
    r = isd.parse_line(record(add=LAYERS))
    assert r["time_utc"] == pd.Timestamp("2024-01-01 00:00")
    assert r["report_type"] == "FM-15"
    assert r["wind_dir"] == 300 and r["wind_speed"] == 1.5
    assert r["ceiling_m"] == 4572 and r["temp_c"] == 26.0
    assert r["layers"] == [(2, 549.0), (4, 4572.0), (7, 9144.0)]
    assert np.isnan(r["gf_total"])


def test_cloud_cover_and_ceiling_rules():
    r = isd.parse_line(record(add=LAYERS))
    # METAR summation rule: total cover = largest layer code (07 = BKN) ; ceiling = lowest layer coded 5-8
    assert isd.total_cover_code(r) == 7
    assert isd.ceiling_from_layers(r) == 9144
    assert isd.COVER_TENTHS[7] == 9 and isd.COVER_TENTHS[4] == 5 and isd.COVER_TENTHS[2] == 3
    # GF1 total cover takes priority when reported (a SYNOP with 7 oktas)
    s = isd.parse_line(record(report="FM-12", add="GF107991011999005401999999"))
    assert isd.total_cover_code(s) == 7
    # a METAR with no cloud groups (CAVOK/NSC) -> no cloud, no ceiling
    c = isd.parse_line(record(cavok="Y"))
    assert isd.total_cover_code(c) == 0.0 and isd.ceiling_from_layers(c) == np.inf
    # overcast at 300 m -> ceiling 300 m
    o = isd.parse_line(record(add="GA1081+003001999"))
    assert isd.ceiling_from_layers(o) == 300 and isd.total_cover_code(o) == 8


def test_quality_codes_and_calm():
    bad = isd.parse_line(record(tq="3", wsq="7"))        # 3 and 7 = erroneous
    assert np.isnan(bad["temp_c"]) and np.isnan(bad["wind_speed"])
    calm = isd.parse_line(record(wtype="C", ws="0000"))
    assert calm["wind_speed"] == 0.0 and np.isnan(calm["wind_dir"])
    miss = isd.parse_line(record(ceil="99999", wdir="999"))
    assert np.isnan(miss["ceiling_m"]) and np.isnan(miss["wind_dir"])
    # remarks are not parsed as cloud groups
    rem = isd.parse_line(record(add="MA1101201999999REMMET079METAR GA1081+003001999"))
    assert rem["layers"] == []


def test_hourly_metar_selects_top_of_hour_and_converts_time():
    lines = [record(time="0000", add=LAYERS), record(time="0030", add=LAYERS),
             record(report="FM-12", time="0000", add="GF107991011999005401999999")]
    df = pd.DataFrame([isd.parse_line(x) for x in lines])
    df["cover_code"] = [isd.total_cover_code(isd.parse_line(x)) for x in lines]
    df["ceiling_layers_m"] = 9144.0
    h = isd.hourly_metar(df)
    assert len(h) == 1 and h.index[0] == pd.Timestamp("2024-01-01 08:00")   # UTC + 8
    assert h["cover_tenths"].iloc[0] == 9


def minutes(start, n):
    return pd.date_range(pd.Timestamp(start) + pd.Timedelta(minutes=1), periods=n, freq="min")


def test_hourly_wind_direction_vector_mean_and_completeness():
    idx = minutes("2024-01-01 00:00", 120)
    d = np.where(np.arange(120) % 2 == 0, 350.0, 10.0)
    w = pd.DataFrame({"S1": d}, index=idx)
    w.iloc[60:80, 0] = np.nan                    # second hour has only 40 of 60 readings
    h, c = met.hourly("wind-direction", w)
    assert h.index.tolist() == [pd.Timestamp("2024-01-01 01:00"), pd.Timestamp("2024-01-01 02:00")]
    # the scalar mean of 350 and 10 would be 180; the unit-vector mean is north
    assert min(h["S1"].iloc[0], 360 - h["S1"].iloc[0]) == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(h["S1"].iloc[1]) and c["S1"].iloc[1] == 40
    assert met.unit_vector_mean_deg([350, 10]) == pytest.approx(0.0, abs=1e-9) or \
        met.unit_vector_mean_deg([350, 10]) == pytest.approx(360.0, abs=1e-9)
    assert met.unit_vector_mean_deg([80, 100]) == pytest.approx(90.0)


def test_hourly_speed_rain_and_hour_ending():
    idx = minutes("2024-01-01 00:00", 60)
    h, _ = met.hourly("wind-speed", pd.DataFrame({"S1": 2.0}, index=idx))
    assert h["S1"].iloc[0] == pytest.approx(2 * 0.514444)            # knots -> m/s
    # 45 readings is enough, 44 is not
    w = pd.DataFrame({"S1": 1.0}, index=idx)
    w.iloc[45:, 0] = np.nan
    assert not np.isnan(met.hourly("air-temperature", w)[0]["S1"].iloc[0])
    w.iloc[44:, 0] = np.nan
    assert np.isnan(met.hourly("air-temperature", w)[0]["S1"].iloc[0])
    # 5-minute rain totals summed into the hour ending at 01:00
    r_idx = pd.date_range("2024-01-01 00:05", periods=12, freq="5min")
    hr, _ = met.hourly("rainfall", pd.DataFrame({"S1": 0.2}, index=r_idx))
    assert hr.index[0] == pd.Timestamp("2024-01-01 01:00") and hr["S1"].iloc[0] == pytest.approx(2.4)
