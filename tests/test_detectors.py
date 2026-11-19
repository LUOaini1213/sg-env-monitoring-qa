"""Robust z-scores, CUSUM, persistence and the isolation-forest wrapper on hand-made series."""
import numpy as np
import pandas as pd
import pytest

from envqa import detectors as Dt


def test_robust_z_by_hand():
    # window 5 of trailing values [10, 12, 11, 13, 9]: median 11; absolute deviations of those
    # values from their own trailing centres are not needed here because we check the 6th point
    # directly against a constant series where the MAD is zero -> the floor applies.
    e = pd.Series([5.0] * 10 + [8.0])
    z = Dt.robust_z(e, window=5, min_periods=5, floor=0.5)
    # centre = 5, MAD = 0 -> scale = floor 0.5 -> z = (8 - 5) / 0.5 = 6
    assert z.iloc[-1] == pytest.approx(6.0)
    # not enough history -> NaN
    assert z.iloc[:5].isna().all()


def test_robust_z_uses_mad_scale():
    # alternating 0, 2 -> trailing median 1 (window 4 of 0,2,0,2 has median 1), absolute deviations
    # all 1 -> MAD 1 -> scale 1.4826; a value of 4 gives z = (4 - 1) / 1.4826 = 2.0235
    e = pd.Series([0.0, 2.0] * 6 + [4.0])
    z = Dt.robust_z(e, window=4, min_periods=4, floor=0.01)
    assert z.iloc[-1] == pytest.approx(3 / 1.4826, rel=1e-6)


def test_spatial_residual_by_hand():
    lx = pd.DataFrame({"a": [1.0, 5.0], "b": [2.0, 1.0], "c": [3.0, 2.0]})
    r = Dt.spatial_residual(lx)
    # a - median(b, c): 1 - 2.5 = -1.5 ; 5 - 1.5 = 3.5
    assert r["a"].tolist() == [-1.5, 3.5]
    assert r["b"].tolist() == [2.0 - 2.0, 1.0 - 3.5]


def test_cusum_by_hand():
    # k = 0.5, h = 2: S+ = 0.5, 1.0, 1.5, 2.0, 2.5 (> 2 -> alarm, reset to 0), 0.5
    z = pd.DataFrame({"a": [1.0] * 6})
    m = Dt.cusum(z, k=0.5, h=2.0)
    assert m["a"].tolist() == [False, False, False, False, True, False]
    # the negative side: S- = max(0, S- - z - k)
    z2 = pd.DataFrame({"a": [-3.0, -3.0, 0.0]})
    assert Dt.cusum(z2, k=0.5, h=4.0)["a"].tolist() == [False, True, False]
    # NaN leaves the statistic unchanged and is never an alarm
    z3 = pd.DataFrame({"a": [2.0, np.nan, 2.0]})
    assert Dt.cusum(z3, k=0.5, h=2.5)["a"].tolist() == [False, False, True]


def test_persist():
    m = pd.Series([False, True, False, False, False, True, False])
    assert Dt.persist(m, 2).tolist() == [False, True, True, True, False, True, True]
    assert Dt.persist(m, 0).tolist() == m.tolist()


def test_isolation_forest_scores_outlier_higher():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(500, 3)), columns=list("abc"))
    X.iloc[-1] = [8.0, 8.0, 8.0]
    tm = np.ones(len(X), bool)
    model = Dt.fit_iforest(X, tm, seed=0, n_estimators=50)
    s = Dt.iforest_score(model, X)
    assert s.iloc[-1] > s.iloc[:-1].max()
    X2 = X.copy()
    X2.iloc[0, 0] = np.nan
    assert np.isnan(Dt.iforest_score(model, X2).iloc[0])
    with pytest.raises(ValueError):
        Dt.fit_iforest(X, np.zeros(len(X), bool))


def test_best_threshold_picks_best_f1():
    score = pd.Series([0.1, 0.2, 0.3, 0.9, 0.95])
    truth = pd.Series([False, False, False, True, True])
    thr, q, grid = Dt.best_threshold(score, truth, np.ones(5, bool), [0.2, 0.6])
    # quantile 0.6 (linear): position 0.6 * 4 = 2.4 -> 0.3 + 0.4 * (0.9 - 0.3) = 0.54
    # -> flags 0.9 and 0.95 exactly -> F1 = 1 ; quantile 0.2 -> 0.18 -> four flags, F1 = 2/3
    assert q == 0.6 and thr == pytest.approx(0.54)
    assert max(g["f1"] for g in grid) == 1.0


def test_air_features_copy_and_flat_lengths():
    idx = pd.date_range("2020-01-01", periods=6, freq="h")
    w = pd.DataFrame({"a": [1, 2, 3, 3, 3, 4], "b": [1, 2, 3, 5, 6, 4], "c": [9, 8, 7, 6, 5, 4]},
                     index=idx, dtype=float)
    f = Dt.air_features(w, window=3, min_periods=2)
    assert f["rl"]["a"].tolist() == [1, 1, 1, 2, 3, 1]
    # a equals b at hours 0-2 (run 1, 2, 3) and at hour 5; c equals a and b only at hour 5
    assert f["copy_rl"]["a"].tolist() == [1, 2, 3, 0, 0, 1]
    assert f["lx"]["a"].iloc[0] == pytest.approx(np.log(2))


def test_robust_flag_needs_a_score_strictly_above_k():
    # added in review 2026-11-19: |z| equal to k is not flagged, just above is
    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    zs = pd.DataFrame({"west": [3.0, -3.0, 3.01, np.nan], "east": [0.0, 2.99, -3.01, 1.0]}, index=idx)
    m = Dt.robust_air_flags({"zs": zs}, k=3.0)
    assert m["west"].tolist() == [False, False, True, False]
    assert m["east"].tolist() == [False, False, True, False]
