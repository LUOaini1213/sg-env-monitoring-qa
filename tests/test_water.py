"""Water QA: clock repair on a real GECCO excerpt, detectors and scoring on hand-made frames."""
import numpy as np
import pandas as pd
import pytest

from envqa import water as W


def test_clock_repair_on_real_excerpt(fix):
    d = W.load(fix / "gecco_dst_excerpt.csv")
    out, flags = W.repair_clock(d)
    # the clock falls back from 02:59 to 02:00 on 30 Oct 2016: one backward jump, 60 repeated local times
    assert (flags["code"] == "TS_BACKWARD").sum() == 1
    assert flags.loc[flags["code"] == "TS_BACKWARD", "timestamp"].iloc[0] == pd.Timestamp("2016-10-30 02:00")
    assert (flags["code"] == "TS_DUPLICATE").sum() == 120          # both copies of 60 local minutes
    assert out["Time"].is_monotonic_increasing and not out["Time"].duplicated().any()
    assert (out["Time"].diff().dropna() == pd.Timedelta(minutes=1)).all()
    # rows after the jump are shifted by exactly one hour; the local time is kept
    assert (out["Time"] - out["Time_local"]).max() == pd.Timedelta(hours=1)
    assert (out["Time"] - out["Time_local"]).min() == pd.Timedelta(0)


def frame(n=200, start="2016-09-01"):
    t = pd.date_range(start, periods=n, freq="min")
    d = pd.DataFrame({"Time": t, "EVENT": False})
    for c in W.QUALITY + W.OPERATIONAL:
        d[c] = 1.0
    return d


def test_rule_flags_and_event_detector():
    d = frame()
    d.loc[100, "pH"] = 3.0                # outside 6-9.5 -> RANGE (and RATE)
    d.loc[150, "Redox"] = 1.0 + 50        # jump of 50 against a limit of 10 -> RATE
    limits = {c: 10.0 for c in W.QUALITY + W.OPERATIONAL}
    limits["pH"] = 0.5
    f = W.qa_flags(d, limits)
    # range: the constant value 1.0 is outside the plausible ranges of pH (6-9.5), Redox (200-1000)
    # and Leit (50-1000), so every row of those three is flagged; the test checks the planted ones
    r = f[f["code"] == "RATE"]
    assert set(zip(r["series"], r["timestamp"])) >= {("pH", d.loc[100, "Time"]), ("Redox", d.loc[150, "Time"])}
    ev = W.rule_event_flags(d, f[f["code"].isin(["RATE"])])
    assert ev[100] and ev[150] and ev.sum() == 4      # jump in and jump out for each


def test_robust_scores_by_hand():
    d = frame(n=2000)
    d["Cl"] = 0.17
    d.loc[1999, "Cl"] = 0.27
    res = {c: 0.01 for c in W.QUALITY}
    z = W.robust_scores(d, res, short=30, long=200)
    # trailing median 0.17, MAD 0 -> scale = resolution 0.01 -> |0.27 - 0.17| / 0.01 = 10
    assert z["Cl"].iloc[-1] == pytest.approx(10.0)
    assert z["Cl"].iloc[-2] == pytest.approx(0.0)


def test_score_detector_by_hand():
    d = frame(n=10)
    d.loc[3:5, "EVENT"] = True                    # one event, minutes 3-5
    pred = pd.Series([False, False, False, False, True, True, False, False, True, False])
    s, per = W.score_detector(pred, d, np.ones(10, bool))
    assert (s["tp"], s["fp"], s["fn"]) == (2, 1, 1)
    assert s["events"] == 1 and s["events_detected"] == 1 and s["median_delay_min"] == 1.0
    assert s["alarm_episodes"] == 2 and s["false_episodes"] == 1


def test_rate_limits_and_resolution_use_development_only():
    d = frame(n=300, start="2016-09-20 22:00")       # SPLIT is 2016-09-21 00:00: first 120 rows are development
    d["Cl"] = np.where(np.arange(300) % 2 == 0, 0.10, 0.11)    # changes of 0.01 every minute in development
    d.loc[200:, "Cl"] = np.where(np.arange(100) % 2 == 0, 0.10, 0.50)   # big changes only after the split
    lim = W.rate_limits(d)
    assert lim["Cl"] == pytest.approx(5 * 0.01, rel=1e-6)
    res = W.resolution(d)
    assert res["Cl"] == pytest.approx(0.01, rel=1e-6)
