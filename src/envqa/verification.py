"""Verification of the plume implementation against published worked examples.

Sources (US government works, public domain):
* SCREEN3 Model User's Guide, EPA-454/B-95-004 (1995): Figure 2 (point source, complex terrain
  screen) and Figure 5 (flare release, full meteorology) print fluxes, plume heights, sigmas,
  mixing heights and concentrations to about four significant figures.
* D. B. Turner, Workbook of Atmospheric Dispersion Estimates, PHS Publication 999-AP-26 (revised
  1970), Chapter 7: Problems 1-3 (answers to two significant figures) and Table 7-1 (sigmas read
  from the Pasquill-Gifford graphs, class B).
* NEA, Computation of the Pollutant Standards Index (PSI), worked example (PM2.5 40 -> 83).

Tolerances: 'printed' values must agree when the model value is rounded to the printed number of
significant figures (or within 0.1%); 'graph' values (sigmas read from a figure) within 6%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import dispersion as D, psi


def sig_round(x: float, sig: int) -> float:
    if x == 0 or not np.isfinite(x):
        return x
    return float(f"{x:.{sig}g}")


def _row(source, case, quantity, published, model, sig=None, rel_tol=None):
    if sig is not None:
        ok = sig_round(model, sig) == sig_round(published, sig) or abs(model / published - 1) <= 0.001
        tol = f"same {sig} significant figures"
    else:
        ok = abs(model / published - 1) <= rel_tol
        tol = f"within {rel_tol:.0%}"
    return {"source": source, "case": case, "quantity": quantity, "published": published, "model": model,
            "rel_error": model / published - 1, "tolerance": tol, "pass": bool(ok)}


def screen3_point() -> list[dict]:
    src = "SCREEN3 User's Guide, Figure 2"
    hs, ds, vs, ts, ta = 100.0, 2.5, 25.0, 450.0, 293.0
    rows = [_row(src, "point source", "buoyancy flux (m4/s3)", 133.643, D.buoyancy_flux(vs, ds, ts, ta), sig=6),
            _row(src, "point source", "momentum flux (m4/s2)", 635.851, D.momentum_flux(vs, ds, ts, ta), sig=6)]
    r = D.plume_rise(6, hs, ds, vs, ts, ta, 2.5)
    rows.append(_row(src, "F, 2.5 m/s at stack", "final stable plume height (m)", 192.9, hs + r["dh"], sig=4))
    rows.append(_row(src, "F, 2.5 m/s at stack", "distance to final rise (m)", 151.3, r["xf"], sig=4))
    o = D.point_concentration(100.0, np.array([1000.0]), np.array([0.0]), 0.0, 4, 15.0, hs, ds, vs, ts, ta,
                              urban=False, terrain=150.0)
    rows.append(_row(src, "D, u10 15 m/s, x 1000 m, terrain 150 m", "stack-height wind (m/s)", 21.2, o["us"], sig=3))
    rows.append(_row(src, "D, u10 15 m/s, x 1000 m, terrain 150 m", "plume height above stack (m)", 32.9,
                     float(o["he"][0]) - hs, sig=3))
    rows.append(_row(src, "D, u10 15 m/s, x 1000 m, terrain 150 m", "24-h concentration = 0.4 x 1-h (ug/m3)", 161.1,
                     0.4 * float(o["chi"][0]), sig=4))
    return rows


FLARE_ROWS = [  # x (m), class, u10, plume height, sigma_y, sigma_z, mixing height, conc (ug/m3)
    (300, 1, 3.0, 344.28, 78.46, 57.07, 960.0, 0.2501e-03),
    (500, 1, 3.0, 344.28, 121.51, 113.75, 960.0, 66.54),
    (700, 1, 3.0, 344.28, 162.21, 220.50, 960.0, 741.2),
    (800, 1, 1.5, 578.45, 210.37, 308.17, 579.5, 944.9),
    (1000, 1, 1.5, 578.45, 247.92, 473.16, 579.5, 1449.0),
    (2000, 1, 1.0, 812.62, 432.95, 1978.42, 813.6, 957.5),
    (250, 5, 1.0, 233.54, 38.05, 36.05, 10000.0, 0.7733e-04),
]


def screen3_flare() -> list[dict]:
    """Figure 5: buoyancy flux 165.803 m4/s3 and effective release height 110.115 m are taken as
    printed (SCREEN3's flare pre-processing is not re-implemented); everything downstream is."""
    src = "SCREEN3 User's Guide, Figure 5"
    fb, hs, q, ta = 165.803, 110.115, 1000.0, 293.0
    rows = []
    for x, st, u10, ph, sy_p, sz_p, zi_p, c_p in FLARE_ROWS:
        us = D.wind_at_stack(u10, 10.0, hs, st, False)
        r = D.buoyant_final(st, fb, us, ta)
        he = hs + r["dh"]
        dh_x = min(1.60 * fb ** (1 / 3) * x ** (2 / 3) / us, r["dh"])
        sy = float(D.bid(D.sigma_y_rural(np.array([x]), st), dh_x)[0])
        sz = float(D.bid(D.sigma_z_rural(np.array([x]), st), dh_x)[0])
        zi = D.mixing_height(u10, he, st)
        v = float(D.vertical_term(0.0, np.array([he]), np.array([sz]), zi, st <= 4 and zi < 10000)[0])
        c = float(D.gaussian(q, us, sy, sz, 0.0, v))
        case = f"class {'ABCDEF'[st - 1]}, u10 {u10:g} m/s, x {x} m"
        rows += [_row(src, case, "plume height (m)", ph, he, sig=5),
                 _row(src, case, "sigma y (m)", sy_p, sy, sig=4),
                 _row(src, case, "sigma z (m)", sz_p, sz, sig=4),
                 _row(src, case, "mixing height (m)", zi_p, zi, sig=4),
                 _row(src, case, "1-h concentration (ug/m3)", c_p, c, sig=4)]
    return rows


def turner_problems() -> list[dict]:
    src = "Turner (1970) workbook, Chapter 7"
    rows = []
    # Problem 1: ground-level source, D, x = 3 km, u = 7 m/s, Q = 3 g/s, sigma_y 190 m, sigma_z 65 m
    c1 = float(D.gaussian(3.0, 7.0, 190.0, 65.0, 0.0, D.vertical_term(0.0, 0.0, 65.0, 1e9, False))) / 1e6
    rows.append(_row(src, "Problem 1", "chi (g/m3)", 1.1e-5, c1, sig=2))
    # Problem 2: H = 60 m, D, x = 500 m (solution), u = 6 m/s, Q = 80 g/s, sigma_y 36 m, sigma_z 18.5 m
    c2 = float(D.gaussian(80.0, 6.0, 36.0, 18.5, 0.0, D.vertical_term(0.0, 60.0, 18.5, 1e9, False))) / 1e6
    rows.append(_row(src, "Problem 2", "chi (g/m3)", 3.3e-5, c2, sig=2))
    # Problem 3: as problem 2 at y = 50 m
    c3 = float(D.gaussian(80.0, 6.0, 36.0, 18.5, 50.0, D.vertical_term(0.0, 60.0, 18.5, 1e9, False))) / 1e6
    rows.append(_row(src, "Problem 3", "chi (g/m3)", 1.3e-5, c3, sig=2))
    # sigmas used in problems 1-2 against the ISC3 fit to the same Pasquill-Gifford curves
    rows.append(_row(src, "Problem 1 (D, 3 km)", "sigma y vs ISC3 fit (m)", 190.0,
                     float(D.sigma_y_rural(np.array([3000.0]), 4)[0]), rel_tol=0.06))
    rows.append(_row(src, "Problem 1 (D, 3 km)", "sigma z vs ISC3 fit (m)", 65.0,
                     float(D.sigma_z_rural(np.array([3000.0]), 4)[0]), rel_tol=0.06))
    rows.append(_row(src, "Problem 2 (D, 0.5 km)", "sigma y vs ISC3 fit (m)", 36.0,
                     float(D.sigma_y_rural(np.array([500.0]), 4)[0]), rel_tol=0.06))
    rows.append(_row(src, "Problem 2 (D, 0.5 km)", "sigma z vs ISC3 fit (m)", 18.5,
                     float(D.sigma_z_rural(np.array([500.0]), 4)[0]), rel_tol=0.06))
    # Table 7-1, class B sigmas read from the graphs
    for xk, sy_t, sz_t in ((0.5, 83, 51), (1.0, 157, 110), (2.0, 295, 230), (3.0, 425, 365)):
        rows.append(_row(src, f"Table 7-1 (B, {xk:g} km)", "sigma y vs ISC3 fit (m)", sy_t,
                         float(D.sigma_y_rural(np.array([xk * 1000]), 2)[0]), rel_tol=0.06))
        rows.append(_row(src, f"Table 7-1 (B, {xk:g} km)", "sigma z vs ISC3 fit (m)", sz_t,
                         float(D.sigma_z_rural(np.array([xk * 1000]), 2)[0]), rel_tol=0.06))
    return rows


def nea_psi_example() -> list[dict]:
    return [_row("NEA PSI computation note", "24-h PM2.5 = 40 ug/m3", "PM2.5 sub-index", 83,
                 float(psi.round_half_up(psi.sub_index(40.0, "pm25_twenty_four_hourly"))), sig=2)]


def run_all() -> pd.DataFrame:
    return pd.DataFrame(screen3_point() + screen3_flare() + turner_problems() + nea_psi_example())
