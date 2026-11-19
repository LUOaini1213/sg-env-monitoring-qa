"""Rule flags on hand-made tables, and timestamp repair on a real excerpt of the NEA archive."""
import numpy as np
import pandas as pd
import pytest

from envqa import air, qaflags as Q

H = pd.Timedelta(hours=1)


def wide(data, start="2020-01-01 01:00"):
    idx = pd.date_range(start, periods=len(next(iter(data.values()))), freq="h")
    return pd.DataFrame(data, index=idx, dtype=float)


def test_archive_excerpt_repairs(fix):
    # real rows of the archive around its four timestamp errors (see results/air/timestamp_repairs.csv)
    raw = air.read_archive_raw(fix / "archive_pm25_excerpt.csv")
    parsed = air.parse_archive_timestamps(raw["timestamp_text"])
    flags, rep = Q.check_timestamps(parsed, H, "t", raw["timestamp_text"])
    codes = flags["code"].value_counts().to_dict()
    assert codes["TS_UNPARSEABLE"] == 1
    assert codes["TS_DUPLICATE"] == 6          # three duplicated stamps, both copies flagged
    assert codes["TS_REPAIRED"] == 4
    repaired = set(flags.loc[flags["code"] == "TS_REPAIRED", "timestamp"])
    assert repaired == {pd.Timestamp("2016-03-07 12:00"), pd.Timestamp("2016-04-04 00:00"),
                        pd.Timestamp("2018-04-25 00:00"), pd.Timestamp("2018-08-16 03:00")}
    # the genuine copies keep their stamps; nothing is left unrepaired, duplicated or out of order
    assert rep.notna().all() and not rep.duplicated().any() and rep.is_monotonic_increasing
    # the 12-hour slip: the row stamped "7/3/2016 0:00" between 11:00 and 13:00 becomes 12:00
    i = raw.index[(raw["timestamp_text"] == "7/3/2016 0:00")].tolist()
    assert [rep[j] for j in i] == [pd.Timestamp("2016-03-07 00:00"), pd.Timestamp("2016-03-07 12:00")]


def test_unrepairable_row_is_dropped():
    # neighbours 3 h apart leave two possible slots: no repair, the row is marked NaT
    ts = pd.Series(pd.to_datetime(["2020-01-01 01:00", None, "2020-01-01 04:00"]))
    flags, rep = Q.check_timestamps(ts, H, "t", pd.Series(["a", "bad", "c"]))
    assert pd.isna(rep[1])
    assert "TS_REPAIRED" not in set(flags["code"])
    gaps = flags[flags["code"] == "TS_GAP"]["timestamp"].tolist()
    assert gaps == [pd.Timestamp("2020-01-01 02:00"), pd.Timestamp("2020-01-01 03:00")]


def test_backward_clock():
    ts = pd.Series(pd.to_datetime(["2016-10-30 02:58", "2016-10-30 02:59", "2016-10-30 02:00", "2016-10-30 02:01"]))
    f = Q.check_backward_clock(ts, "t")
    assert len(f) == 1 and f.iloc[0]["timestamp"] == pd.Timestamp("2016-10-30 02:00")
    assert Q.check_backward_clock(pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"])), "t").empty


def test_rate_flag_by_hand():
    # changes: +10, +70 (flag), -5, then NaN breaks the comparison
    w = wide({"a": [10, 20, 90, 85, np.nan, 200]})
    f = Q.flag_rate(w, 60.0, "t")
    assert f["timestamp"].tolist() == [w.index[2]]
    assert f.iloc[0]["value"] == 90 and f.iloc[0]["reference"] == 20
    # exactly at the limit is not flagged
    assert Q.flag_rate(wide({"a": [0, 60]}), 60.0, "t").empty


def test_run_length_and_flatline():
    v = pd.Series([1, 1, 2, 2, 2, np.nan, 2], dtype=float)
    assert Q.run_length_equal(v).tolist() == [1, 2, 1, 2, 3, 0, 1]
    w = wide({"a": [5, 5, 5, 5, 6, 6, 7]})
    f = Q.flag_flatline(w, 3, "t")
    assert f["timestamp"].tolist() == [w.index[2], w.index[3]]
    # min_value excludes low stuck values
    assert Q.flag_flatline(w, 3, "t", min_value=10).empty


def test_region_deviation_by_hand():
    # row 0: a = 100, others 10, 12, 11 -> median 11; |100 - 11| = 89 > max(40, 1.5 * 11) -> flag
    # row 1: a = 50, others 20, 22, 21 -> median 21; |50 - 21| = 29 < 40 -> no flag
    w = wide({"a": [100, 50], "b": [10, 20], "c": [12, 22], "d": [11, 21]})
    f = Q.flag_region_deviation(w, 40.0, 1.5, "t")
    assert len(f) == 1 and f.iloc[0]["series"] == "a" and f.iloc[0]["reference"] == 11
    assert f.iloc[0]["threshold"] == pytest.approx(40.0)
    # relative limit binds at high levels: others median 100, limit 150; a = 260 -> 160 > 150 -> flag
    w2 = wide({"a": [260], "b": [100], "c": [100], "d": [100]})
    f2 = Q.flag_region_deviation(w2, 40.0, 1.5, "t")
    assert f2.iloc[0]["threshold"] == pytest.approx(150.0)
    # fewer than three other regions present -> no comparison (two others here)
    w3 = wide({"a": [100], "b": [10], "c": [12], "d": [np.nan]})
    assert Q.flag_region_deviation(w3, 40.0, 1.5, "t").empty


def test_others_median():
    w = wide({"a": [1.0], "b": [2.0], "c": [10.0]})
    m = Q.others_median(w)
    assert m.iloc[0].tolist() == [6.0, 5.5, 1.5]


def test_region_copy_by_hand():
    # equal at hours 1, 2, 3 -> the run reaches 3 at hour 3: both series flagged there only
    w = wide({"a": [1, 2, 3, 4, 5], "b": [9, 2, 3, 4, 8], "c": [7, 7, 7, 7, 7]})
    f = Q.flag_region_copy(w, 3, "t")
    assert sorted(f["series"].tolist()) == ["a", "b"]
    assert set(f["timestamp"]) == {w.index[3]}
    assert f[f["series"] == "a"].iloc[0]["detail"] == "equal to b for 3 steps"


def test_range_missing_and_mask():
    w = wide({"a": [-1, 5, 1001, np.nan]})
    r = Q.flag_range(w, 0.0, 1000.0, "t")
    assert r["timestamp"].tolist() == [w.index[0], w.index[2]]
    m = Q.flag_missing(w, "t")
    assert m["timestamp"].tolist() == [w.index[3]]
    mask = Q.flagged_mask(Q.concat([r, m]), w.index, w.columns, codes=["RANGE"])
    assert mask["a"].tolist() == [True, False, True, False]
    assert Q.flagged_mask(Q.empty(), w.index, w.columns).values.sum() == 0


def test_every_flag_code_is_documented():
    from envqa import config
    doc = (config.DOCS / "qa_flags.md").read_text(encoding="utf-8")
    for code in Q.FLAGS:
        assert f"`{code}`" in doc, code
