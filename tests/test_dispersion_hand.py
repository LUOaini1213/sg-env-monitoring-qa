"""Gaussian plume pieces checked against values worked out by hand (arithmetic in the comments).

g = 9.80616 m/s2 as in ISC3/SCREEN3.
"""
import numpy as np
import pytest

from envqa import dispersion as D


def approx(x, rel=1e-4, abs_=None):
    return pytest.approx(x, rel=rel, abs=abs_)


# ---------------------------------------------------------------- the plume equation

def test_ground_source_centreline():
    # chi = Q / (pi u sy sz) for H = 0, y = 0, z = 0 (Turner eq. 3.4)
    # = 10 g/s / (pi * 5 * 50 * 20) = 10 / 15707.96 = 6.3662e-4 g/m3 = 636.62 ug/m3
    v = D.vertical_term(0.0, 0.0, 20.0, 1e9, False)          # exp(0) + exp(0) = 2
    assert float(v) == pytest.approx(2.0)
    chi = D.gaussian(10.0, 5.0, 50.0, 20.0, 0.0, v)
    assert float(chi) == approx(636.62, rel=1e-4)


def test_elevated_source_off_axis():
    # Q = 100 g/s, u = 4 m/s, sy = 60, sz = 25, H = 50, y = 30, receptor at ground
    # prefactor 1e8 / (2 pi 4 60 25) = 2652.58; lateral exp(-0.5 * 0.25) = 0.882497
    # vertical 2 exp(-0.5 * (50/25)^2) = 2 exp(-2) = 0.270671
    # chi = 2652.58 * 0.882497 * 0.270671 = 633.61 ug/m3
    v = D.vertical_term(0.0, 50.0, 25.0, 1e9, False)
    assert float(v) == approx(0.270671, rel=1e-5)
    assert float(D.gaussian(100.0, 4.0, 60.0, 25.0, 30.0, v)) == approx(633.61, rel=1e-4)


def test_lid_reflections_by_hand():
    # zr = 0, he = 100, sz = 80, zi = 200:
    # direct + ground image: 2 exp(-0.5 (100/80)^2) = 2 exp(-0.78125) = 0.915666
    # first lid images at +-(400 - 100) = 300: 2 exp(-0.5 (300/80)^2) = 2 * 8.84e-4 = 0.001768
    # next at 500 (exp(-19.5)) and beyond are negligible -> V = 0.917434
    assert float(D.vertical_term(0.0, 100.0, 80.0, 200.0, True)) == approx(0.917434, rel=1e-5)
    # well mixed when sz/zi >= 1.6: V = sqrt(2 pi) * 400 / 200 = 5.013257
    assert float(D.vertical_term(0.0, 100.0, 400.0, 200.0, True)) == approx(5.013257, rel=1e-6)
    # plume above the lid does not reach the ground
    assert float(D.vertical_term(0.0, 250.0, 80.0, 200.0, True)) == 0.0
    # sz/zi = 1.1 is below the 1.6 switch, so the image series is summed term by term (written out here);
    # with the plume at 50 m (not mid-layer) the series is 2.76724, 0.36% above the well-mixed value
    # sqrt(2 pi) * 1.1 = 2.75729, so using the well-mixed form too early would show
    sz, zi, he = 220.0, 200.0, 50.0
    series = 2 * np.exp(-0.5 * (he / sz) ** 2)
    for i in range(1, 7):
        for h in (2 * i * zi - he, 2 * i * zi + he):
            series += 2 * np.exp(-0.5 * (h / sz) ** 2)
    assert series == pytest.approx(2.767240, rel=1e-6)
    assert float(D.vertical_term(0.0, he, sz, zi, True)) == pytest.approx(series, rel=1e-9)
    # without the lid the image series is not added
    assert float(D.vertical_term(0.0, 100.0, 80.0, 200.0, False)) == approx(0.915666, rel=1e-5)


def test_receptor_height_terms():
    # zr = 10, he = 10, sz = 10: exp(0) + exp(-0.5 * (20/10)^2) = 1 + exp(-2) = 1.135335
    assert float(D.vertical_term(10.0, 10.0, 10.0, 1e9, False)) == approx(1.135335, rel=1e-6)


# ---------------------------------------------------------------- plume rise

def test_fluxes_by_hand():
    # Fb = g vs ds^2 (Ts - Ta) / (4 Ts) = 9.80616 * 10 * 4 * 100 / 1600 = 24.5154
    assert D.buoyancy_flux(10, 2, 400, 300) == approx(24.5154, rel=1e-9)
    # Fm = vs^2 ds^2 Ta / (4 Ts) = 100 * 4 * 300 / 1600 = 75
    assert D.momentum_flux(10, 2, 400, 300) == approx(75.0, rel=1e-12)
    # gas cooler than air: no buoyancy
    assert D.buoyancy_flux(10, 2, 290, 300) == 0.0


def test_neutral_buoyant_rise_by_hand():
    # crossover dTc = 0.0297 * 400 * 10^(1/3) / 2^(2/3) = 16.12 K < dT = 100 K -> buoyant
    # dh = 21.425 Fb^0.75 / us = 21.425 * 24.5154^0.75 / 5 = 21.425 * 11.0174 / 5 = 47.21 m
    # xf = 49 Fb^0.625 = 49 * 7.3858 = 361.91 m
    r = D.plume_rise(4, 50, 2, 10, 400, 300, 5.0)
    assert r["mode"] == "buoyant"
    assert r["dh"] == approx(47.2096, rel=1e-4)
    assert r["xf"] == approx(361.906, rel=1e-4)


def test_large_flux_branch():
    # Fb >= 55 uses 38.71 Fb^0.6 / us and xf = 119 Fb^0.4. vs 20, ds 4, Ts 500, Ta 300:
    # Fb = 9.80616 * 20 * 16 * 200 / 2000 = 9.80616 * 32 = 313.797
    # crossover dTc = 0.00575 * 500 * 20^(2/3) / 4^(1/3) = 13.3 K < 200 K -> buoyant
    # dh = 38.71 * 313.797^0.6 / 4 = 38.71 * 31.477 / 4 = 304.6 m ; xf = 119 * 313.797^0.4 = 119 * 9.9695 = 1186.4 m
    r = D.plume_rise(3, 100, 4, 20, 500, 300, 4.0)
    assert r["fb"] == approx(313.797, rel=1e-5)
    assert r["dh"] == approx(304.6, rel=5e-4)
    assert r["xf"] == approx(1186.4, rel=5e-4)


def test_stable_buoyant_rise_by_hand():
    # class F: s = g * 0.035 / Ta = 9.80616 * 0.035 / 300 = 0.00114405
    # dh = 2.6 (Fb / (us s))^(1/3) = 2.6 * (24.5154 / 0.00343216)^(1/3) = 2.6 * 19.259 = 50.07 m
    # xf = 2.0715 us / sqrt(s) = 6.2145 / 0.0338238 = 183.73 m
    r = D.plume_rise(6, 50, 2, 10, 400, 300, 3.0)
    assert r["s"] == approx(0.00114405, rel=1e-5)
    assert r["dh"] == approx(50.07, rel=1e-3)
    assert r["xf"] == approx(183.73, rel=1e-4)
    # class E uses 0.020 K/m: s = 9.80616 * 0.02 / 300 = 6.5374e-4
    assert D.plume_rise(5, 50, 2, 10, 400, 300, 3.0)["s"] == approx(6.5374e-4, rel=1e-4)


def test_momentum_rise_when_not_buoyant():
    # Ts = Ta: Fb = 0 -> momentum: dh = 3 ds vs / us = 3 * 2 * 10 / 5 = 12 m
    r = D.plume_rise(4, 50, 2, 10, 300, 300, 5.0)
    assert r["mode"] == "momentum"
    assert r["dh"] == approx(12.0, rel=1e-12)
    # stable momentum: min(1.5 (Fm / (us sqrt(s)))^(1/3), 3 ds vs / us)
    # Fm = 100 * 4 * 300 / 1200 = 100 ; s = 0.00114405 ; us = 5
    # 1.5 * (100 / (5 * 0.0338238))^(1/3) = 1.5 * (591.30)^(1/3) = 1.5 * 8.394 = 12.59 > 12 -> 12
    rs = D.plume_rise(6, 50, 2, 10, 300, 300, 5.0)
    assert rs["dh"] == approx(12.0, rel=1e-12)


def test_gradual_rise_capped():
    # buoyant gradual rise 1.60 Fb^(1/3) x^(2/3) / us at x = 100 m, Fb = 24.5154, us = 5:
    # 1.6 * 2.9047 * 21.544 / 5 = 20.03 m (below the final 47.21 m)
    r = D.plume_rise(4, 50, 2, 10, 400, 300, 5.0)
    assert float(D.gradual_rise(100.0, r, 4, 2, 10, 5.0)) == approx(20.03, rel=1e-3)
    # far away it is capped at the final rise
    assert float(D.gradual_rise(5000.0, r, 4, 2, 10, 5.0)) == approx(r["dh"], rel=1e-12)


def test_stack_tip_downwash():
    # vs = 6 < 1.5 * us = 7.5: hs' = 50 + 2 * 2 * (6/5 - 1.5) = 48.8 m
    assert D.stack_tip_downwash(50, 2, 6, 5) == approx(48.8, rel=1e-12)
    # vs = 8 >= 7.5: no change
    assert D.stack_tip_downwash(50, 2, 8, 5) == 50


def test_wind_profile():
    # rural D, p = 0.15: 3 * (60/10)^0.15 = 3 * 1.30835 = 3.92504 m/s
    assert D.wind_at_stack(3.0, 10.0, 60.0, 4, False) == approx(3.92504, rel=1e-5)
    # urban D, p = 0.25: 3 * 6^0.25 = 4.69525 m/s
    assert D.wind_at_stack(3.0, 10.0, 60.0, 4, True) == approx(4.69525, rel=1e-5)
    # rural F, p = 0.55: 2 * 6^0.55 = 2 * 2.6807 = 5.3614
    assert D.wind_at_stack(2.0, 10.0, 60.0, 6, False) == approx(2 * 6 ** 0.55, rel=1e-12)
    # never below 1 m/s at stack height
    assert D.wind_at_stack(0.5, 10.0, 10.0, 4, False) == 1.0


# ---------------------------------------------------------------- dispersion coefficients

def test_rural_sigmas_by_hand():
    # C at 1 km: sy = 465.11628 * 1 * tan(0.017453293 * 12.5) = 465.11628 * 0.221695 = 103.114 m
    assert float(D.sigma_y_rural(np.array([1000.0]), 3)[0]) == approx(103.114, rel=1e-5)
    # C: sz = 61.141 x^0.91465 -> 61.141 m at 1 km
    assert float(D.sigma_z_rural(np.array([1000.0]), 3)[0]) == approx(61.141, rel=1e-9)
    # D at 2 km: TH = 0.017453293 (8.333 - 0.72382 ln 2) = 0.136682 rad -> sy = 930.2326 * 0.137540 = 127.944
    assert float(D.sigma_y_rural(np.array([2000.0]), 4)[0]) == approx(127.944, rel=1e-5)
    # D, 1.01-3.00 km segment: sz = 32.093 * 2^0.64403 = 50.151 m
    assert float(D.sigma_z_rural(np.array([2000.0]), 4)[0]) == approx(50.151, rel=1e-4)
    # D, 0.31-1.00 km segment at exactly 1 km: 32.093 * 1^0.81066 = 32.093
    assert float(D.sigma_z_rural(np.array([1000.0]), 4)[0]) == approx(32.093, rel=1e-9)
    # F, 0.21-0.70 km at 0.5 km: 14.457 * 0.5^0.78407 = 14.457 * 0.58075 = 8.396 m
    assert float(D.sigma_z_rural(np.array([500.0]), 6)[0]) == approx(14.457 * 0.5 ** 0.78407, rel=1e-12)
    # A beyond 3.11 km is set to 5000 m
    assert float(D.sigma_z_rural(np.array([4000.0]), 1)[0]) == 5000.0
    # A just below 3.11 km: 453.85 * 3.11^2.1166 = 5011 m -> capped at 5000 ; at 3.1 km: 4977 m, not capped
    assert float(D.sigma_z_rural(np.array([3110.0]), 1)[0]) == 5000.0
    assert float(D.sigma_z_rural(np.array([3100.0]), 1)[0]) == approx(453.85 * 3.1 ** 2.1166, rel=1e-12)
    # B grows past 5000 m beyond about 33 km: 109.3 * 40^1.0971 = 109.3 * 57.2 = 6,255 m -> capped
    assert float(D.sigma_z_rural(np.array([40000.0]), 2)[0]) == 5000.0


def test_sigma_z_range_boundaries():
    # E at exactly 0.10 km belongs to the first range (x <= 0.10): 24.260 * 0.1^0.83660
    assert float(D.sigma_z_rural(np.array([100.0]), 5)[0]) == approx(24.260 * 0.1 ** 0.83660, rel=1e-12)
    # just above 0.10 km the second range applies: 23.331 * x^0.81956
    assert float(D.sigma_z_rural(np.array([101.0]), 5)[0]) == approx(23.331 * 0.101 ** 0.81956, rel=1e-12)
    # B at 0.30 km is in the 0.21-0.40 range: 98.483 * 0.3^0.98332
    assert float(D.sigma_z_rural(np.array([300.0]), 2)[0]) == approx(98.483 * 0.3 ** 0.98332, rel=1e-12)


def test_urban_sigmas_by_hand():
    # D, 1 km: sy = 0.16 * 1000 / sqrt(1.4) = 135.225 ; sz = 0.14 * 1000 / sqrt(1.3) = 122.788
    sy, sz = D.sigmas(np.array([1000.0]), 4, True)
    assert float(sy[0]) == approx(135.225, rel=1e-5)
    assert float(sz[0]) == approx(122.788, rel=1e-5)
    # B, 500 m: sy = 160 / sqrt(1.2) = 146.059 ; sz = 0.24 * 500 * sqrt(1.5) = 146.969
    sy, sz = D.sigmas(np.array([500.0]), 2, True)
    assert float(sy[0]) == approx(146.059, rel=1e-5)
    assert float(sz[0]) == approx(146.969, rel=1e-5)
    # C: sz = 0.20 x -> 100 m at 500 m
    assert float(D.sigma_z_urban(np.array([500.0]), 3)[0]) == approx(100.0, rel=1e-12)
    # E and F share the same urban curves: sz = 0.08 x (1 + 0.0015 x)^-0.5 -> 80 / sqrt(2.5) at 1 km
    assert float(D.sigma_z_urban(np.array([1000.0]), 5)[0]) == approx(80 / np.sqrt(2.5), rel=1e-12)


def test_buoyancy_induced_dispersion():
    # sqrt(30^2 + (35 / 3.5)^2) = sqrt(1000) = 31.6228
    assert float(D.bid(30.0, 35.0)) == approx(31.6228, rel=1e-5)


# ---------------------------------------------------------------- geometry and mixing height

def test_plume_coordinates():
    # wind FROM the north: a receptor 1 km south is 1 km downwind, on the axis
    x, y = D.to_plume_coords(np.array([0.0]), np.array([-1000.0]), 0.0)
    assert float(x[0]) == approx(1000.0, abs_=1e-9) and float(y[0]) == approx(0.0, abs_=1e-9)
    # wind FROM the west: a receptor 500 m east is downwind
    x, y = D.to_plume_coords(np.array([500.0]), np.array([0.0]), 270.0)
    assert float(x[0]) == approx(500.0, abs_=1e-9) and float(y[0]) == approx(0.0, abs_=1e-9)
    # wind from the west, receptor 200 m north: crosswind 200 m, not downwind
    x, y = D.to_plume_coords(np.array([0.0]), np.array([200.0]), 270.0)
    assert float(x[0]) == approx(0.0, abs_=1e-9) and abs(float(y[0])) == approx(200.0, abs_=1e-9)
    # upwind receptors have negative x
    x, _ = D.to_plume_coords(np.array([0.0]), np.array([1000.0]), 0.0)
    assert float(x[0]) < 0


def test_mixing_height_rule():
    assert D.mixing_height(2.0, 100.0, 4) == 640.0       # 320 * 2
    assert D.mixing_height(1.0, 400.0, 2) == 401.0       # plume above 320 m -> he + 1
    assert D.mixing_height(3.0, 100.0, 5) == 10000.0     # stable: unlimited
    assert D.mixing_height(3.0, 100.0, 6) == 10000.0


def test_point_concentration_upwind_is_zero_and_urban_f_is_e():
    o = D.point_concentration(1.0, np.array([-500.0, 500.0]), np.array([0.0, 0.0]), 0.0, 4, 3.0,
                              60, 5, 18, 373, 303, urban=True)
    assert o["chi"][0] == 0.0 and o["chi"][1] > 0
    f = D.point_concentration(1.0, np.array([800.0]), np.array([0.0]), 0.0, 6, 2.0, 60, 5, 18, 373, 303, urban=True)
    e = D.point_concentration(1.0, np.array([800.0]), np.array([0.0]), 0.0, 5, 2.0, 60, 5, 18, 373, 303, urban=True)
    assert f["stab_used"] == 5
    assert float(f["chi"][0]) == approx(float(e["chi"][0]), rel=1e-12)


def test_hourly_field_accumulates():
    # two identical hours: max equals the single-hour field, sum is twice it; a missing hour is skipped
    dx = np.array([0.0, 0.0])
    dy = np.array([-800.0, 800.0])
    one = D.hourly_field(1.0, dx, dy, [(3.0, 0.0, 303.0, 4)], 60, 5, 18, 373, True)
    two = D.hourly_field(1.0, dx, dy, [(3.0, 0.0, 303.0, 4), (3.0, 0.0, 303.0, 4), (np.nan, 0.0, 303.0, 4)],
                         60, 5, 18, 373, True)
    assert two["n"] == 2
    assert np.allclose(two["max"], one["max"]) and np.allclose(two["sum"], 2 * one["sum"])
    assert one["max"][1] == 0.0 and one["max"][0] > 0     # wind from north: only the southern receptor
    assert two["argmax"][1] == -1
    # winds below 1 m/s are treated as 1 m/s. A small, non-buoyant source (rise 3 ds vs / us = 6 m) keeps
    # the plume low, so the mixing height 320 * u10 (128 m at 0.4 m/s, 320 m at 1 m/s) matters.
    slow = D.hourly_field(1.0, dx, dy, [(0.4, 0.0, 303.0, 4)], 60, 1, 2, 303, True)
    unit = D.hourly_field(1.0, dx, dy, [(1.0, 0.0, 303.0, 4)], 60, 1, 2, 303, True)
    assert unit["max"][0] > 0
    assert np.allclose(slow["max"], unit["max"], rtol=1e-12)
    low_lid = D.point_concentration(1.0, np.array([800.0]), np.array([0.0]), 0.0, 4, 1.0, 60, 1, 2, 303, 303,
                                    urban=True, zi=128.0)
    assert float(low_lid["chi"][0]) != pytest.approx(float(unit["max"][0]), rel=1e-3)


def test_well_mixed_formula_applies_from_sigma_z_over_zi_of_1_6():
    # added in review 2026-11-19: ISC3 switches to uniform mixing at sigma_z / z_i >= 1.6 whatever the number of
    # image terms; with one image term the reflection sum is far from the well-mixed value, so the switch shows
    zi, he = 100.0, 50.0
    for ratio in (1.6, 1.7, 1.9):
        v = D.vertical_term(0.0, he, ratio * zi, zi, True, n_images=1)
        assert float(v) == pytest.approx(np.sqrt(2 * np.pi) * ratio, rel=1e-12)
    below = D.vertical_term(0.0, he, 1.5 * zi, zi, True, n_images=1)
    assert float(below) != pytest.approx(np.sqrt(2 * np.pi) * 1.5, rel=1e-3)
