"""Air QA building blocks: loaders on real fixtures, labels, synthetic faults, episode rules."""
import json

import numpy as np
import pandas as pd
import pytest

from envqa import air, airqa, evaluate


def test_v1_loader_on_real_fixture(fix, tmp_path, monkeypatch):
    # lay the two real JSON fixtures out like the cache and load them
    from envqa import config
    root = tmp_path / "datagov_v1" / "pm25" / "2019"
    root.mkdir(parents=True)
    import gzip
    for name in ("2019-09-14", "2019-09-15T0000"):
        with gzip.open(root / f"{name}.json.gz", "wb") as f:
            f.write((fix / f"v1_pm25_{name}.json").read_bytes())
    monkeypatch.setattr(config, "CACHE", tmp_path)
    long = air.load_api_long("pm25", "2019-09-14", "2019-09-15")
    w = air.api_wide(long, "pm25_one_hourly")
    # the day query returns 01:00-23:00 (23 hours); the 00:00 reading of 15 Sep comes from date_time
    assert len(w) == 24
    assert w.index.min() == pd.Timestamp("2019-09-14 01:00") and w.index.max() == pd.Timestamp("2019-09-15 00:00")
    assert w.loc["2019-09-15 00:00"].tolist() == [87.0, 97.0, 89.0, 76.0, 75.0]   # north south east west central
    assert set(long["query"]) == {"date", "date_time"}
    js = json.loads((fix / "v1_pm25_2019-09-14.json").read_text())
    first = js["items"][0]
    assert w.loc["2019-09-14 01:00", "west"] == first["readings"]["pm25_one_hourly"]["west"]


def test_hourly_index():
    idx = air.hourly_index("2020-01-01", "2020-01-02")
    assert idx[0] == pd.Timestamp("2020-01-01 01:00") and idx[-1] == pd.Timestamp("2020-01-03 00:00")
    assert len(idx) == 48


def test_revision_labels_by_hand():
    idx = pd.date_range("2020-01-01 01:00", periods=3, freq="h")
    feed = pd.DataFrame({"a": [10, 30, np.nan], "b": [5, 5, 15]}, index=idx, dtype=float)
    arch = pd.DataFrame({"a": [10, 18, 7], "b": [5, 16, 24]}, index=idx, dtype=float)
    lab, comp, diff = airqa.revision_labels(feed, arch, threshold=10)
    assert diff.loc[idx[1]].tolist() == [12.0, -11.0]
    assert lab.loc[idx[1]].tolist() == [True, True]
    # a change of 9 is not a revision; exactly the threshold (10) would be: check with 9 and 10
    assert bool(lab.loc[idx[2], "b"]) is False
    lab10, _, _ = airqa.revision_labels(feed, arch + pd.DataFrame({"a": [0, 0, 0], "b": [0, 0, 1]}, index=idx),
                                        threshold=10)
    assert bool(lab10.loc[idx[2], "b"]) is True
    assert lab.values.sum() == 2
    assert bool(comp.loc[idx[2], "a"]) is False


def test_inject_faults_properties():
    idx = pd.date_range("2020-01-01 01:00", periods=24 * 120, freq="h")
    rng = np.random.default_rng(0)
    base = pd.DataFrame(rng.uniform(5, 30, size=(len(idx), 5)).round(), index=idx, columns=list("abcde"))
    rows = np.ones(len(idx), bool)
    x, truth, faults = airqa.inject_faults(base, rows, n_per_type=3, seed=7)
    assert faults["type"].value_counts().to_dict() == {t: 3 for t in airqa.FAULT_TYPES}
    # the truth mask covers exactly the injected lengths and nothing else changed
    assert truth.values.sum() == faults["length"].sum()
    changed = (x != base) & base.notna()
    assert not (changed & ~truth).values.any()
    for _, f in faults.iterrows():
        seg = x.loc[f["start"]:f["end"], f["series"]]
        if f["type"] == "zero":
            assert (seg == 0).all()
        if f["type"] == "stuck":
            assert seg.nunique() == 1
        if f["type"] == "offset":
            d = seg - base.loc[f["start"]:f["end"], f["series"]]
            assert np.allclose(d, d.iloc[0]) and 20 <= d.iloc[0] <= 40
    # faults in one series are separated by at least 24 h
    for s, g in faults.sort_values("start").groupby("series"):
        gaps = (g["start"].iloc[1:].to_numpy() - g["end"].iloc[:-1].to_numpy()) / pd.Timedelta(hours=1)
        assert (gaps > 24).all()


def test_episode_rule_and_cusum_by_hand():
    idx = pd.date_range("2020-01-01 01:00", periods=4, freq="h")
    a = pd.DataFrame({"n": [60, 60, 10, 60], "s": [60, 10, 10, 60], "e": [60, 60, 10, 10],
                      "w": [10, 60, 10, 10], "c": [10, 10, 10, 10]}, index=idx, dtype=float)
    # regions above 55: 3, 3, 0, 2 -> alarm where at least 3
    assert airqa.episode_rule(a).tolist() == [True, True, False, False]
    # one-sided CUSUM, k = 0.5, h = 1: z = 1, 1, 0, 2 -> S = 0.5, 1.0, 0.5, 2.0 -> alarm only at the last
    z = pd.Series([1.0, 1.0, 0.0, 2.0], index=idx)
    assert airqa.cusum_1sided(z, 0.5, 1.0).tolist() == [False, False, False, True]
    assert airqa.cusum_1sided(pd.Series([np.nan, 3.0]), 0.5, 1.0).tolist() == [False, True]
    # S is floored at zero: after a clean spell (z = -3) the statistic restarts from 0, not from -3.5
    # S = 0, 0.5, 1.0, 1.5 -> alarm at the last step
    assert airqa.cusum_1sided(pd.Series([-3.0, 1.0, 1.0, 1.0]), 0.5, 1.0).tolist() == [False, False, False, True]


def test_log_ratio_by_hand():
    idx = pd.date_range("2020-01-01 01:00", periods=5, freq="h")
    a = pd.DataFrame({r: [9.0, 9.0, 9.0, 9.0, 29.0] for r in "abc"}, index=idx)
    lr = airqa.log_ratio(a, window=4)
    # last hour: log(1 + 29) - log(1 + median of the previous 4 hours = 9) = log(30/10) = log 3
    assert lr.iloc[-1] == pytest.approx(np.log(3.0))


def test_load_events_windows():
    ev = airqa.load_events()
    assert {"event_id", "start", "end", "period"} <= set(ev.columns)
    e = ev[ev["event_id"] == "H2023-10"].iloc[0]
    # first hour of the start day to the 24:00 of the end day
    assert e["start"] == pd.Timestamp("2023-10-07 01:00") and e["end"] == pd.Timestamp("2023-10-08 00:00")
    assert set(ev["period"]) == {"train", "test"}
    assert ev[ev["period"] == "test"]["start"].min() >= pd.Timestamp("2019-01-01")


def test_score_faults():
    idx = pd.date_range("2020-01-01", periods=6, freq="h")
    truth = pd.DataFrame({"a": [0, 1, 1, 0, 0, 0]}, index=idx).astype(bool)
    mask = pd.DataFrame({"a": [0, 0, 1, 0, 0, 1]}, index=idx).astype(bool)
    faults = pd.DataFrame({"type": ["spike"], "series": ["a"], "start": [idx[1]], "end": [idx[2]], "length": [2]})
    by, cells = airqa.score_faults(mask, truth, faults, np.ones(6, bool))
    assert by.iloc[0]["recall"] == 1.0 and by.iloc[0]["median_delay"] == 1.0
    assert (cells["tp"], cells["fp"], cells["fn"]) == (1, 1, 1)


def test_rules_are_a_priori_constants():
    # the thresholds documented in docs/qa_flags.md
    assert airqa.RULES["RATE"]["max_step"] == 60.0
    assert airqa.RULES["FLAT"]["min_run"] == 8
    assert airqa.RULES["REGION_DEV"] == {"abs_thr": 40.0, "rel_thr": 1.5}
    assert airqa.RULES["REGION_COPY"]["min_run"] == 24
    assert airqa.REVISION_THRESHOLD == 10.0


def test_match_on_episode_windows_uses_pre():
    idx = pd.date_range("2020-01-01 01:00", periods=200, freq="h")
    al = pd.Series(False, index=idx)
    al.iloc[50] = True
    ev = pd.DataFrame({"event_id": ["X"], "start": [idx[100]], "end": [idx[120]]})
    per, s, _ = evaluate.match_events(al, ev, pre=airqa.EVENT_PRE)
    assert bool(per["detected"].iloc[0]) and per["delay"].iloc[0] == -50
