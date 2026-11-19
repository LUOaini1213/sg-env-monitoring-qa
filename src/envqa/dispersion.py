"""Gaussian plume screening model for one elevated point source.

This is a screening-level implementation of the steady-state Gaussian plume equation with the
algorithms of the US EPA ISC3 model (User's Guide Vol. II, EPA-454/B-95-003b, 1995) as used by
SCREEN3 (EPA-454/B-95-004): power-law wind profile, Briggs plume rise with stack-tip downwash,
Pasquill-Gifford (rural) or Briggs/McElroy-Pooler (urban) dispersion coefficients, buoyancy-induced
dispersion, and ground / mixing-lid reflections. It is NOT AERMOD: no boundary-layer similarity
profiles, no building downwash, no terrain, no chemistry or deposition.

Units: metres, seconds, kelvin; emission rate in g/s; concentrations in ug/m3.
"""
from __future__ import annotations

import numpy as np

G = 9.80616            # m/s2, the value ISC3/SCREEN3 use (reproduces SCREEN3's printed fluxes)
P_RURAL = {1: 0.07, 2: 0.07, 3: 0.10, 4: 0.15, 5: 0.35, 6: 0.55}
P_URBAN = {1: 0.15, 2: 0.15, 3: 0.20, 4: 0.25, 5: 0.30, 6: 0.30}
DTHETA_DZ = {5: 0.020, 6: 0.035}   # K/m, ISC3 defaults for E and F

# ISC3 Table 1-1: sigma_y = 465.11628 x tan(TH), TH = 0.017453293 (c - d ln x), x in km
SY_RURAL = {1: (24.1670, 2.5334), 2: (18.3330, 1.8096), 3: (12.5000, 1.0857),
            4: (8.3330, 0.72382), 5: (6.2500, 0.54287), 6: (4.1667, 0.36191)}
# ISC3 Table 1-2: sigma_z = a x^b, x in km; (upper bound of the x range in km, a, b)
SZ_RURAL = {
    1: [(0.10, 122.800, 0.94470), (0.15, 158.080, 1.05420), (0.20, 170.220, 1.09320),
        (0.25, 179.520, 1.12620), (0.30, 217.410, 1.26440), (0.40, 258.890, 1.40940),
        (0.50, 346.750, 1.72830), (3.11, 453.850, 2.11660), (np.inf, np.nan, np.nan)],
    2: [(0.20, 90.673, 0.93198), (0.40, 98.483, 0.98332), (np.inf, 109.300, 1.09710)],
    3: [(np.inf, 61.141, 0.91465)],
    4: [(0.30, 34.459, 0.86974), (1.00, 32.093, 0.81066), (3.00, 32.093, 0.64403),
        (10.00, 33.504, 0.60486), (30.00, 36.650, 0.56589), (np.inf, 44.053, 0.51179)],
    5: [(0.10, 24.260, 0.83660), (0.30, 23.331, 0.81956), (1.00, 21.628, 0.75660),
        (2.00, 21.628, 0.63077), (4.00, 22.534, 0.57154), (10.00, 24.703, 0.50527),
        (20.00, 26.970, 0.46713), (40.00, 35.420, 0.37615), (np.inf, 47.618, 0.29592)],
    6: [(0.20, 15.209, 0.81558), (0.70, 14.457, 0.78407), (1.00, 13.953, 0.68465),
        (2.00, 13.953, 0.63227), (3.00, 14.823, 0.54503), (7.00, 16.187, 0.46490),
        (15.00, 17.836, 0.41507), (30.00, 22.651, 0.32681), (60.00, 27.074, 0.27436),
        (np.inf, 34.219, 0.21716)],
}
SZ_MAX = 5000.0
# ISC3 Tables 1-3 and 1-4 (Briggs fits to McElroy-Pooler urban data), x in metres
SY_URBAN = {1: 0.32, 2: 0.32, 3: 0.22, 4: 0.16, 5: 0.11, 6: 0.11}
SZ_URBAN = {1: (0.24, 0.001, 0.5), 2: (0.24, 0.001, 0.5), 3: (0.20, 0.0, 0.0),
            4: (0.14, 0.0003, -0.5), 5: (0.08, 0.0015, -0.5), 6: (0.08, 0.0015, -0.5)}


# ------------------------------------------------------------------ wind and source terms

def wind_at_stack(u_ref, z_ref, h, stab: int, urban: bool) -> float:
    """Power-law wind at height h (ISC3 eq. 1-6), not below 1.0 m/s."""
    p = (P_URBAN if urban else P_RURAL)[stab]
    return max(float(u_ref) * (h / z_ref) ** p, 1.0)


def stack_tip_downwash(hs, ds, vs, us) -> float:
    """ISC3 eq. 1-7 (Briggs 1974)."""
    return hs + 2 * ds * (vs / us - 1.5) if vs < 1.5 * us else hs


def buoyancy_flux(vs, ds, ts, ta) -> float:
    """ISC3 eq. 1-8; zero when the gas is not warmer than the air."""
    return max(G * vs * ds**2 * (ts - ta) / (4 * ts), 0.0)


def momentum_flux(vs, ds, ts, ta) -> float:
    """ISC3 eq. 1-9."""
    return vs**2 * ds**2 * ta / (4 * ts)


def stable_s(stab: int, ta: float) -> float:
    return G * DTHETA_DZ[stab] / ta


def buoyant_final(stab: int, fb: float, us: float, ta: float) -> dict:
    """Final buoyant rise and distance to it (ISC3 eqs. 1-12 to 1-15, 1-19, 1-20)."""
    if stab <= 4:
        return {"mode": "buoyant", "fb": fb, "s": np.nan,
                "xf": 49 * fb ** 0.625 if fb < 55 else 119 * fb ** 0.4,
                "dh": 21.425 * fb ** 0.75 / us if fb < 55 else 38.71 * fb ** 0.6 / us}
    s = stable_s(stab, ta)
    return {"mode": "buoyant", "fb": fb, "s": s, "xf": 2.0715 * us / np.sqrt(s),
            "dh": 2.6 * (fb / (us * s)) ** (1 / 3)}


def plume_rise(stab: int, hs, ds, vs, ts, ta, us) -> dict:
    """Final rise and the parameters of gradual rise (ISC3 sections 1.1.4.3-1.1.4.10).

    Returns dict with dh (final rise above hs', m), xf (distance to final rise, m), mode
    ('buoyant' or 'momentum'), fb, fm, s (stable parameter or nan) and xmax (momentum cap)."""
    fb = buoyancy_flux(vs, ds, ts, ta)
    fm = momentum_flux(vs, ds, ts, ta)
    dT = ts - ta
    out = {"fb": fb, "fm": fm, "s": np.nan}
    if stab <= 4:
        dTc = 0.0297 * ts * vs ** (1 / 3) / ds ** (2 / 3) if fb < 55 else 0.00575 * ts * vs ** (2 / 3) / ds ** (1 / 3)
        if dT >= dTc and fb > 0:
            out.update(buoyant_final(stab, fb, us, ta))
        else:
            out["mode"] = "momentum"
            out["dh"] = 3 * ds * vs / us
            if fb <= 0:
                out["xmax"] = 4 * ds * (vs + 3 * us) ** 2 / (vs * us)
            elif fb <= 55:
                out["xmax"] = 49 * fb ** 0.625
            else:
                out["xmax"] = 119 * fb ** 0.4
            out["xf"] = out["xmax"]
    else:
        s = stable_s(stab, ta)
        out["s"] = s
        dTc = 0.019582 * ts * vs * np.sqrt(s)
        if dT >= dTc and fb > 0:
            out.update(buoyant_final(stab, fb, us, ta))
        else:
            out["mode"] = "momentum"
            out["dh"] = min(1.5 * (fm / (us * np.sqrt(s))) ** (1 / 3), 3 * ds * vs / us)
            out["xmax"] = 0.5 * np.pi * us / np.sqrt(s)
            out["xf"] = out["xmax"]
    return out


def gradual_rise(x, rise: dict, stab: int, ds, vs, us):
    """Distance-dependent rise (ISC3 eqs. 1-22 to 1-27), capped at the final rise."""
    x = np.asarray(x, float)
    if rise["mode"] == "buoyant":
        dh = 1.60 * rise["fb"] ** (1 / 3) * np.maximum(x, 0) ** (2 / 3) / us
    else:
        bj = 1 / 3 + us / vs
        xx = np.minimum(np.maximum(x, 0), rise["xmax"])
        if stab <= 4:
            dh = (3 * rise["fm"] * xx / (bj**2 * us**2)) ** (1 / 3)
        else:
            s = rise["s"]
            dh = (3 * rise["fm"] * np.sin(xx * np.sqrt(s) / us) / (bj**2 * us * np.sqrt(s))) ** (1 / 3)
    return np.minimum(dh, rise["dh"])


# ------------------------------------------------------------------ dispersion coefficients

def sigma_y_rural(x_m, stab: int):
    xk = np.asarray(x_m, float) / 1000.0
    c, d = SY_RURAL[stab]
    th = 0.017453293 * (c - d * np.log(xk))
    return 465.11628 * xk * np.tan(th)


def sigma_z_rural(x_m, stab: int):
    xk = np.asarray(x_m, float) / 1000.0
    out = np.full(xk.shape, np.nan)
    lo = -np.inf
    for ub, a, b in SZ_RURAL[stab]:
        m = (xk > lo) & (xk <= ub)
        if np.isnan(a):
            out[m] = SZ_MAX
        else:
            out[m] = a * xk[m] ** b
        lo = ub
    return np.minimum(out, SZ_MAX)


def sigma_y_urban(x_m, stab: int):
    x = np.asarray(x_m, float)
    return SY_URBAN[stab] * x * (1 + 0.0004 * x) ** -0.5


def sigma_z_urban(x_m, stab: int):
    x = np.asarray(x_m, float)
    a, b, e = SZ_URBAN[stab]
    return a * x * (1 + b * x) ** e


def sigmas(x_m, stab: int, urban: bool):
    if urban:
        return sigma_y_urban(x_m, stab), sigma_z_urban(x_m, stab)
    return sigma_y_rural(x_m, stab), sigma_z_rural(x_m, stab)


def bid(sigma, dh):
    """Buoyancy-induced dispersion (ISC3 eqs. 1-48, 1-49): sqrt(sigma^2 + (dh/3.5)^2)."""
    return np.sqrt(np.asarray(sigma, float) ** 2 + (np.asarray(dh, float) / 3.5) ** 2)


# ------------------------------------------------------------------ concentration

def vertical_term(zr, he, sz, zi, reflect_lid: bool, n_images: int = 6):
    """ISC3 eqs. 1-50/1-51: ground and lid reflections; zero if the plume is above the lid."""
    sz = np.asarray(sz, float)
    he = np.asarray(he, float)
    v = np.exp(-0.5 * ((zr - he) / sz) ** 2) + np.exp(-0.5 * ((zr + he) / sz) ** 2)
    if not reflect_lid:
        return v
    for i in range(1, n_images + 1):
        h1 = zr - (2 * i * zi - he)
        h2 = zr + (2 * i * zi - he)
        h3 = zr - (2 * i * zi + he)
        h4 = zr + (2 * i * zi + he)
        v = v + np.exp(-0.5 * (h1 / sz) ** 2) + np.exp(-0.5 * (h2 / sz) ** 2) \
              + np.exp(-0.5 * (h3 / sz) ** 2) + np.exp(-0.5 * (h4 / sz) ** 2)
    v = np.where(sz / zi >= 1.6, np.sqrt(2 * np.pi) * sz / zi, v)
    return np.where(he > zi, 0.0, v)


def gaussian(q_gs, us, sy, sz, y, v):
    """ISC3 eq. 1-1 without decay: chi = Q K V / (2 pi us sy sz) exp(-0.5 (y/sy)^2), K = 1e6."""
    return q_gs * 1e6 / (2 * np.pi * us * sy * sz) * np.exp(-0.5 * (np.asarray(y, float) / sy) ** 2) * v


def mixing_height(u10: float, he: float, stab: int) -> float:
    """SCREEN3: mechanical mixing height 320 u10 for A-D, at least he + 1 m; stable = 10000 m."""
    if stab >= 5:
        return 10000.0
    return max(320.0 * u10, he + 1.0)


def point_concentration(q_gs, x, y, zr, stab: int, u10, hs, ds, vs, ts, ta, urban: bool,
                        z_ref: float = 10.0, zi: float | None = None, terrain: float = 0.0,
                        stack_tip: bool = True, gradual: bool = False) -> dict:
    """Concentration at receptors (arrays x downwind, y crosswind) for one hour of meteorology.

    `terrain` is the receptor height above stack base for simple-terrain checks (ISC3 eq. 1-52,
    truncated at the stack height as in SCREEN3). Returns dict with chi and intermediate terms."""
    stab_eff = 5 if (urban and stab == 6) else stab   # urban mode merges F into E (as SCREEN3 does)
    us = wind_at_stack(u10, z_ref, hs, stab_eff, urban)
    hsp = stack_tip_downwash(hs, ds, vs, us) if stack_tip else hs
    rise = plume_rise(stab_eff, hsp, ds, vs, ts, ta, us)
    x = np.asarray(x, float)
    dh_x = gradual_rise(x, rise, stab_eff, ds, vs, us)
    dh_used = dh_x if gradual else np.full(x.shape, rise["dh"])
    he = hsp + dh_used
    he_eff = he - min(terrain, hs)
    sy0, sz0 = sigmas(np.maximum(x, 1.0), stab_eff, urban)
    sy = bid(sy0, dh_x)
    sz = bid(sz0, dh_x)
    zi_used = mixing_height(u10, float(np.max(he)), stab_eff) if zi is None else zi
    lid = stab_eff <= 4 and zi_used < 10000
    v = vertical_term(zr, he_eff, sz, zi_used, lid)
    chi = np.where(x > 1.0, gaussian(q_gs, us, sy, sz, y, v), 0.0)
    return {"chi": chi, "us": us, "hs_prime": hsp, "rise": rise, "he": he, "sy": sy, "sz": sz, "zi": zi_used,
            "dh_x": dh_x, "stab_used": stab_eff}


def hourly_field(q_gs, dx_east, dy_north, met_rows, hs, ds, vs, ts, urban: bool, zr: float = 0.0,
                 stack_tip: bool = True, gradual: bool = False, zi_scale: float = 1.0,
                 stab_shift: int = 0, wind_scale: float = 1.0, unlimited_mixing: bool = False,
                 z_ref: float = 10.0, store: bool = True):
    """Run the plume for every hour in `met_rows` (iterable of (u10, wd, temp_K, stability)) over
    receptors at offsets (dx_east, dy_north) from the source.

    Returns dict: max, sum, n (hours with a valid calculation), argmax hour index per receptor,
    and the full hours x receptors matrix (float32) when `store` is True."""
    dx = np.asarray(dx_east, float).ravel()
    dy = np.asarray(dy_north, float).ravel()
    rows = list(met_rows)
    mx = np.zeros(dx.size)
    sm = np.zeros(dx.size)
    am = np.full(dx.size, -1)
    full = np.zeros((len(rows), dx.size), dtype=np.float32) if store else None
    n = 0
    for i, (u10, wd, ta, stab) in enumerate(rows):
        if not (np.isfinite(u10) and np.isfinite(wd) and np.isfinite(ta) and np.isfinite(stab)):
            continue
        st = int(min(max(int(stab) + stab_shift, 1), 6))
        u10 = max(float(u10), 1.0)   # winds below 1 m/s are set to 1 m/s (PCRAMMET convention), not skipped
        x, y = to_plume_coords(dx, dy, wd)
        down = x > 1.0
        chi = np.zeros(dx.size)
        if down.any():
            o = point_concentration(q_gs, x[down], y[down], zr, st, u10 * wind_scale, hs, ds, vs, ts, ta,
                                    urban=urban, z_ref=z_ref, stack_tip=stack_tip, gradual=gradual,
                                    zi=None if not unlimited_mixing else 1e9)
            if zi_scale != 1.0 and not unlimited_mixing and o["stab_used"] <= 4:
                zi = max(o["zi"] * zi_scale, float(np.max(o["he"])) + 1.0)
                o = point_concentration(q_gs, x[down], y[down], zr, st, u10 * wind_scale, hs, ds, vs, ts, ta,
                                        urban=urban, z_ref=z_ref, stack_tip=stack_tip, gradual=gradual, zi=zi)
            chi[down] = o["chi"]
        n += 1
        better = chi > mx
        am[better] = i
        mx = np.maximum(mx, chi)
        sm += chi
        if store:
            full[i] = chi
    return {"max": mx, "sum": sm, "n": n, "argmax": am, "full": full}


def to_plume_coords(dx_east, dy_north, wd_from_deg):
    """ISC3 eqs. 1-4/1-5: receptor offsets -> downwind x and crosswind y for wind FROM wd."""
    a = np.radians(wd_from_deg)
    x = -dx_east * np.sin(a) - dy_north * np.cos(a)
    y = dx_east * np.cos(a) - dy_north * np.sin(a)
    return x, y
