"""The plume code against published worked examples. Expected values are the printed values of the
SCREEN3 user's guide (EPA-454/B-95-004, Figures 2 and 5) and the answers in Turner's workbook
(1970, Chapter 7), typed in here from the documents; they are not output of this code."""
import numpy as np
import pytest

from envqa import dispersion as D, verification as V


def test_screen3_point_example():
    # Figure 2: Q 100 g/s, stack 100 m, diameter 2.5 m, exit 25 m/s, 450 K, ambient 293 K, rural
    assert D.buoyancy_flux(25, 2.5, 450, 293) == pytest.approx(133.643, abs=0.0005)
    assert D.momentum_flux(25, 2.5, 450, 293) == pytest.approx(635.851, abs=0.0005)
    r = D.plume_rise(6, 100, 2.5, 25, 450, 293, 2.5)          # F, 2.5 m/s at stack height
    assert 100 + r["dh"] == pytest.approx(192.9, abs=0.05)
    assert r["xf"] == pytest.approx(151.3, abs=0.05)
    # simple-terrain 24-h value at 1000 m, terrain 150 m chopped at stack height: D, u10 15 m/s
    o = D.point_concentration(100, np.array([1000.0]), np.array([0.0]), 0.0, 4, 15.0, 100, 2.5, 25, 450, 293,
                              urban=False, terrain=150.0)
    assert o["us"] == pytest.approx(21.2, abs=0.05)
    assert float(o["he"][0]) - 100 == pytest.approx(32.9, abs=0.05)   # includes stack-tip downwash
    assert 0.4 * float(o["chi"][0]) == pytest.approx(161.1, abs=0.05)


@pytest.mark.parametrize("row", V.FLARE_ROWS)
def test_screen3_flare_table(row):
    # Figure 5 rows: buoyancy flux 165.803 and effective height 110.115 m as printed
    x, st, u10, ph, sy_p, sz_p, zi_p, c_p = row
    fb, hs = 165.803, 110.115
    us = D.wind_at_stack(u10, 10.0, hs, st, False)
    r = D.buoyant_final(st, fb, us, 293.0)
    he = hs + r["dh"]
    dh_x = min(1.60 * fb ** (1 / 3) * x ** (2 / 3) / us, r["dh"])
    sy = float(D.bid(D.sigma_y_rural(np.array([x]), st), dh_x)[0])
    sz = float(D.bid(D.sigma_z_rural(np.array([x]), st), dh_x)[0])
    zi = D.mixing_height(u10, he, st)
    v = float(D.vertical_term(0.0, np.array([he]), np.array([sz]), zi, st <= 4 and zi < 10000)[0])
    c = float(D.gaussian(1000.0, us, sy, sz, 0.0, v))
    assert he == pytest.approx(ph, abs=0.006)
    assert sy == pytest.approx(sy_p, abs=0.011)
    assert sz == pytest.approx(sz_p, abs=0.011)
    assert zi == pytest.approx(zi_p, abs=0.051)
    assert c == pytest.approx(c_p, rel=1e-3)


def test_turner_problems():
    # Problem 1: chi = Q / (pi sy sz u) = 3 / (pi 190 65 7) = 1.1e-5 g/m3
    v1 = D.vertical_term(0.0, 0.0, 65.0, 1e9, False)
    assert float(D.gaussian(3.0, 7.0, 190.0, 65.0, 0.0, v1)) / 1e6 == pytest.approx(1.1e-5, abs=0.05e-5)
    # Problem 2: 80 g/s, H 60 m, u 6, sy 36, sz 18.5 -> 3.3e-5 g/m3
    v2 = D.vertical_term(0.0, 60.0, 18.5, 1e9, False)
    assert float(D.gaussian(80.0, 6.0, 36.0, 18.5, 0.0, v2)) / 1e6 == pytest.approx(3.3e-5, abs=0.05e-5)
    # Problem 3: same at y = 50 m -> 1.3e-5 g/m3
    assert float(D.gaussian(80.0, 6.0, 36.0, 18.5, 50.0, v2)) / 1e6 == pytest.approx(1.3e-5, abs=0.05e-5)


@pytest.mark.parametrize("xk,sy_t,sz_t", [(0.5, 83, 51), (1.0, 157, 110), (2.0, 295, 230), (3.0, 425, 365)])
def test_turner_table_7_1_class_b(xk, sy_t, sz_t):
    # sigmas read from the Pasquill-Gifford graphs; the ISC3 fits should be within 6%
    assert float(D.sigma_y_rural(np.array([xk * 1000]), 2)[0]) == pytest.approx(sy_t, rel=0.06)
    assert float(D.sigma_z_rural(np.array([xk * 1000]), 2)[0]) == pytest.approx(sz_t, rel=0.06)


def test_verification_table_all_pass():
    t = V.run_all()
    assert len(t) >= 50
    assert t["pass"].all()
