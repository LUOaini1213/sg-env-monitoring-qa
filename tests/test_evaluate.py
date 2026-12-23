"""Event matching, delays and confusion counts on hand-made cases."""
import math

import numpy as np
import pandas as pd
import pytest

from envqa import evaluate as E


def test_confusion_by_hand():
    c = E.confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 1, 1)
    assert c["precision"] == pytest.approx(2 / 3) and c["recall"] == pytest.approx(2 / 3)
    assert c["f1"] == pytest.approx(2 / 3)
    # nothing predicted: precision undefined, F1 zero because there were positives
    c = E.confusion([0, 0], [1, 0])
    assert math.isnan(c["precision"]) and c["recall"] == 0 and c["f1"] == 0
    # F1 = 2PR/(P+R): P = 1/4, R = 1 -> 0.4
    c = E.confusion([1, 1, 1, 1], [1, 0, 0, 0])
    assert c["f1"] == pytest.approx(0.4)


def test_f1_gain_interval():
    truth = [1, 0, 1, 0]
    # one block: every resample is the full sample. F1 of pred = 2*2/(4+0) = 1, F1 of base = 2*1/(2+1) = 2/3
    g = E.f1_gain_interval([1, 0, 1, 0], [1, 0, 0, 0], truth, ["a"] * 4)
    assert g["blocks"] == 1
    assert g["f1_gain"] == g["ci_low"] == g["ci_high"] == pytest.approx(1 / 3)
    # pred is right in block a only, base in block b only: gain 0, and resamples aa and bb give +1 and -1
    g = E.f1_gain_interval([1, 0, 0, 1], [0, 1, 1, 0], truth, ["a", "a", "b", "b"])
    assert g["f1_gain"] == 0 and g["ci_low"] == -1 and g["ci_high"] == 1


def test_runs():
    s = pd.Series([False, True, True, False, True], index=pd.date_range("2020-01-01", periods=5, freq="h"))
    r = E.runs(s)
    assert r["length"].tolist() == [2, 1]
    assert r["start"].tolist() == [s.index[1], s.index[4]] and r["end"].tolist() == [s.index[2], s.index[4]]
    assert E.runs(pd.Series([False, False])).empty


def test_match_events_by_hand():
    idx = pd.date_range("2020-01-01 00:00", periods=48, freq="h")
    al = pd.Series(False, index=idx)
    al.iloc[8:10] = True      # 2 h before event 1 -> early detection, delay -2 h
    al.iloc[20:22] = True     # matches nothing -> false alarm
    al.iloc[31] = True        # inside event 2 -> delay +1 h
    ev = pd.DataFrame({"event_id": ["E1", "E2", "E3"], "start": [idx[10], idx[30], idx[40]],
                       "end": [idx[15], idx[32], idx[42]]})
    per, s, ep = E.match_events(al, ev, pre=pd.Timedelta(hours=3))
    assert per["detected"].tolist() == [True, True, False]
    assert per["delay"].tolist()[:2] == [-2.0, 1.0] and math.isnan(per["delay"].iloc[2])
    assert (s["events"], s["detected"], s["alarm_episodes"], s["false_alarm_episodes"]) == (3, 2, 3, 1)
    assert s["recall"] == pytest.approx(2 / 3) and s["precision"] == pytest.approx(2 / 3)
    assert s["median_delay"] == pytest.approx(-0.5)
    assert ep["true_alarm"].tolist() == [True, False, True]
    # without the pre-window the early alarm is a false alarm and E1 is missed
    per0, s0, _ = E.match_events(al, ev)
    assert per0["detected"].tolist() == [False, True, False] and s0["false_alarm_episodes"] == 2


def test_match_events_minutes_unit():
    idx = pd.date_range("2020-01-01", periods=10, freq="min")
    al = pd.Series([False, False, False, True, False, False, False, False, False, False], index=idx)
    ev = pd.DataFrame({"event_id": ["W"], "start": [idx[1]], "end": [idx[5]]})
    per, s, _ = E.match_events(al, ev, unit=pd.Timedelta(minutes=1))
    assert per["delay"].iloc[0] == 2.0


def test_delays_to_flags_and_label_runs():
    idx = pd.date_range("2020-01-01", periods=6, freq="h")
    lab = pd.DataFrame({"a": [0, 1, 1, 1, 0, 0], "b": [0, 0, 0, 0, 1, 1]}, index=idx).astype(bool)
    runs = E.label_runs(lab)
    assert runs[["series", "length"]].values.tolist() == [["a", 3], ["b", 2]]
    flags = pd.DataFrame({"a": [0, 0, 0, 1, 0, 0], "b": [1, 0, 0, 0, 0, 0]}, index=idx).astype(bool)
    d = E.delays_to_flags(flags, runs)
    assert d["detected"].tolist() == [True, False]
    assert d["delay"].iloc[0] == 2.0 and np.isnan(d["delay"].iloc[1])


def test_alarm_exactly_at_the_event_start_counts_with_zero_delay():
    # added in review 2026-11-19: the event window is inclusive at its start
    idx = pd.date_range("2026-01-01 00:00", periods=6, freq="h")
    alarm = pd.Series([False, False, True, False, False, False], index=idx)
    events = pd.DataFrame({"event_id": ["e1"], "start": [idx[2]], "end": [idx[4]]})
    per, summary, _ = E.match_events(alarm, events)
    assert bool(per.loc[0, "detected"]) and per.loc[0, "delay"] == 0.0
    assert per.loc[0, "alarm_hours_in_window"] == 1 and summary["recall"] == 1.0
