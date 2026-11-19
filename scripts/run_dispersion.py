"""Gaussian plume screening for the hypothetical stack with real hourly meteorology.

Writes results/dispersion/* and results/figures/dispersion_*.png. Needs data/derived/met_hourly_<year>.csv
(from scripts/run_met.py) and the region boundary in the cache (scripts/fetch_data.py datasets).
Screening only: this is not AERMOD and its numbers are not compliance results.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from envqa import config, dispersion as D, util  # noqa: E402

OUT = config.RESULTS / "dispersion"
HALF = 10000.0     # grid half-width, m
STEP = 250.0       # grid spacing, m
COARSE = 500.0     # spacing for the sensitivity runs
NO2_1H_TARGET = 200.0     # ug/m3, Singapore Ambient Air Quality Target (WHO), 1-hour mean
NO2_ANNUAL_TARGET = 40.0  # ug/m3, annual mean


def source():
    s = pd.read_csv(config.DATA / "inputs" / "hypothetical_source.csv").set_index("parameter")["value"]
    return {"lat": float(s["latitude"]), "lon": float(s["longitude"]), "hs": float(s["stack_height"]),
            "ds": float(s["stack_diameter"]), "vs": float(s["exit_velocity"]), "ts": float(s["exit_temperature"]),
            "q": float(s["nox_emission_rate"]), "urban": s["dispersion"] == "urban"}


def grid(src, step):
    p = gpd.GeoSeries([Point(src["lon"], src["lat"])], crs=4326).to_crs(3414).iloc[0]
    xs = np.arange(-HALF, HALF + step / 2, step)
    gx, gy = np.meshgrid(xs, xs)
    pts = gpd.GeoSeries(gpd.points_from_xy(gx.ravel() + p.x, gy.ravel() + p.y), crs=3414)
    land = gpd.read_file(config.CACHE / "datagov_datasets" / "mp2019_region_boundary.geojson").to_crs(3414)
    on_land = pts.within(land.union_all()).to_numpy()
    return gx.ravel(), gy.ravel(), pts, on_land, land, p


def met_rows(year):
    m = pd.read_csv(config.DATA / "derived" / f"met_hourly_{year}.csv", parse_dates=["hour_ending"])
    rows = list(zip(m["wind_speed"], m["wind_dir"], m["temp_c"] + 273.15, m["stability"]))
    return m, rows


def stats(res, on_land, q):
    """Summary of a run in ug/m3 for emission rate q (the field is computed for 1 g/s)."""
    mx = res["max"] * q
    mean = res["sum"] / max(res["n"], 1) * q
    land_mx = mx[on_land]
    return {"max_1h_all": float(mx.max()), "max_1h_land": float(land_mx.max()),
            "max_annual_mean_land": float(mean[on_land].max()), "max_annual_mean_all": float(mean.max()),
            "hours": int(res["n"])}


def main(year=config.DISPERSION_YEAR):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    src = source()
    m, rows = met_rows(year)
    gx, gy, pts, on_land, land, p = grid(src, STEP)
    base = D.hourly_field(1.0, gx, gy, rows, src["hs"], src["ds"], src["vs"], src["ts"], src["urban"])
    q = src["q"]
    full = base["full"]  # hours x receptors, ug/m3 per g/s
    valid_hours = np.array([all(np.isfinite(v) for v in r) for r in rows])
    full_v = full[valid_hours]
    k999 = int(np.ceil(0.999 * full_v.shape[0]))  # 99.9th percentile = about the 9th highest hour
    p999 = np.partition(full_v, k999 - 1, axis=0)[k999 - 1]
    mean = base["sum"] / base["n"]
    i_max = int(np.argmax(np.where(on_land, base["max"], -1)))
    hr = int(base["argmax"][i_max])
    dist = float(np.hypot(gx[i_max], gy[i_max]))
    bearing = float((np.degrees(np.arctan2(gx[i_max], gy[i_max])) + 360) % 360)
    i_mean = int(np.argmax(np.where(on_land, mean, -1)))
    st_letter = "ABCDEF"[int(rows[hr][3]) - 1]
    summary = {
        "year": year, "hours_in_year": len(rows), "hours_modelled": int(base["n"]),
        "emission_rate_gs": q, "wind_floor_ms": 1.0, "chi_over_q_max_1h_land": float(base["max"][i_max]),
        "max_1h_land": float(base["max"][i_max] * q), "max_1h_all": float(base["max"].max() * q),
        "max_1h_land_distance_m": dist, "max_1h_land_bearing_deg": bearing,
        "max_1h_land_hour": str(m["hour_ending"].iloc[hr]), "max_1h_land_stability": st_letter,
        "max_1h_land_wind_ms": float(rows[hr][0]),
        "p999_1h_land_max": float(p999[on_land].max() * q),
        "annual_mean_land_max": float(mean[i_mean] * q),
        "annual_mean_land_max_distance_m": float(np.hypot(gx[i_mean], gy[i_mean])),
        "max_1h_land_share_of_no2_target": float(base["max"][i_max] * q / NO2_1H_TARGET),
        "annual_mean_land_share_of_no2_target": float(mean[i_mean] * q / NO2_ANNUAL_TARGET),
        "receptors": int(gx.size), "land_receptors": int(on_land.sum()), "grid_step_m": STEP,
        "grid_half_width_m": HALF,
        "source_svy21_x": float(p.x), "source_svy21_y": float(p.y),
        "source_on_land": bool(gpd.GeoSeries([Point(p.x, p.y)], crs=3414).within(land.union_all()).iloc[0]),
    }
    # receptor table (committed): ug/m3 for the hypothetical NOx rate
    ll = pts.to_crs(4326)
    tab = pd.DataFrame({"dx_m": gx, "dy_m": gy, "svy21_x": pts.x, "svy21_y": pts.y, "lat": ll.y, "lon": ll.x,
                        "land": on_land, "max_1h": base["max"] * q, "p999_1h": p999 * q, "annual_mean": mean * q})
    util.write_csv(tab, OUT / f"receptor_grid_{year}.csv", float_format="%.4f")

    # ---- SCREEN3-style worst case along the plume centreline (full meteorology, Table 2 of SCREEN3)
    combos = {1: [1, 1.5, 2, 2.5, 3], 2: [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5],
              3: [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 8, 10], 4: [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 8, 10, 15, 20],
              5: [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5], 6: [1, 1.5, 2, 2.5, 3, 3.5, 4]}
    xs = np.concatenate([np.arange(100, 3000, 25), np.arange(3000, 10001, 100)]).astype(float)
    worst = (0.0, None)
    ta = float(np.nanmean(m["temp_c"])) + 273.15
    for stab, speeds in combos.items():
        if src["urban"] and stab == 6:
            continue
        for u in speeds:
            o = D.point_concentration(q, xs, np.zeros_like(xs), 0.0, stab, u, src["hs"], src["ds"], src["vs"],
                                      src["ts"], ta, urban=src["urban"])
            j = int(np.argmax(o["chi"]))
            if o["chi"][j] > worst[0]:
                worst = (float(o["chi"][j]), {"stability": "ABCDEF"[stab - 1], "u10": u, "x_m": float(xs[j])})
    summary["screen_worst_case_1h"] = worst[0]
    summary["screen_worst_case"] = worst[1]

    # ---- one-at-a-time sensitivity on a coarser grid
    cx, cy, _, c_land, _, _ = grid(src, COARSE)
    def run(**kw):
        s = dict(src)
        opts = {}
        for k, v in kw.items():
            if k in s:
                s[k] = v
            else:
                opts[k] = v
        r = D.hourly_field(1.0, cx, cy, rows, s["hs"], s["ds"], s["vs"], s["ts"], s["urban"], store=False, **opts)
        return stats(r, c_land, q)
    base_c = run()
    cases = [
        ("stack height -20% (48 m)", {"hs": src["hs"] * 0.8}), ("stack height +20% (72 m)", {"hs": src["hs"] * 1.2}),
        ("exit velocity -20%", {"vs": src["vs"] * 0.8}), ("exit velocity +20%", {"vs": src["vs"] * 1.2}),
        ("stack diameter -20%", {"ds": src["ds"] * 0.8}), ("stack diameter +20%", {"ds": src["ds"] * 1.2}),
        ("exit temperature -20 K", {"ts": src["ts"] - 20}), ("exit temperature +20 K", {"ts": src["ts"] + 20}),
        ("wind speed x0.8", {"wind_scale": 0.8}), ("wind speed x1.2", {"wind_scale": 1.2}),
        ("stability one class more unstable", {"stab_shift": -1}),
        ("stability one class more stable", {"stab_shift": 1}),
        ("mixing height x0.5", {"zi_scale": 0.5}), ("mixing height x2", {"zi_scale": 2.0}),
        ("no mixing lid", {"unlimited_mixing": True}),
        ("rural dispersion (Pasquill-Gifford)", {"urban": False}),
        ("no stack-tip downwash", {"stack_tip": False}),
        ("gradual plume rise in the concentration", {"gradual": True}),
    ]
    sens = [{"case": "base case", **base_c}]
    for name, kw in cases:
        sens.append({"case": name, **run(**kw)})
    for other in (2019,):
        f = config.DATA / "derived" / f"met_hourly_{other}.csv"
        if other != year and f.exists():
            _, rows_o = met_rows(other)
            r = D.hourly_field(1.0, cx, cy, rows_o, src["hs"], src["ds"], src["vs"], src["ts"], src["urban"],
                               store=False)
            sens.append({"case": f"meteorological year {other}", **stats(r, c_land, q)})
    sdf = pd.DataFrame(sens)
    for col in ("max_1h_land", "max_annual_mean_land"):
        sdf[f"{col}_change_pct"] = 100 * (sdf[col] / base_c[col] - 1)
    util.write_csv(sdf, OUT / f"sensitivity_{year}.csv", float_format="%.4f")
    summary["sensitivity_grid_step_m"] = COARSE
    summary["sensitivity_base_max_1h_land"] = base_c["max_1h_land"]
    summary["runtime_s"] = time.time() - t0
    util.write_json(summary, OUT / f"summary_{year}.json")

    # ---- maps
    from envqa import plotstyle as ps
    ps.apply()
    n = int(round(2 * HALF / STEP)) + 1
    for field, title, fname, unit in ((base["max"] * q, "Maximum 1-hour NOx (as NO2), " + str(year), "max1h", "ug/m3"),
                                      (mean * q, "Annual mean NOx (as NO2), " + str(year), "annual", "ug/m3")):
        fig, ax = plt.subplots(figsize=(7.2, 6.4))
        land.plot(ax=ax, color="#efeeea", edgecolor=ps.TEXT2, linewidth=0.5)
        Z = field.reshape(n, n)
        X = gx.reshape(n, n) + p.x
        Y = gy.reshape(n, n) + p.y
        # contour levels as fixed shares of the field's maximum, so near and far field stay readable
        levels = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]) * float(field.max())
        cs = ax.contourf(X, Y, Z, levels=levels, cmap=ps.SEQ, alpha=0.8)
        fig.colorbar(cs, ax=ax, label=unit, shrink=0.8)
        ax.plot(p.x, p.y, marker="^", color=ps.CAT[1], markersize=9, linestyle="none", label="hypothetical stack")
        if fname == "max1h":
            ax.plot(gx[i_max] + p.x, gy[i_max] + p.y, marker="x", color=ps.TEXT, markersize=9, linestyle="none",
                    label="highest on land")
        ax.grid(False)
        ax.set_xlim(p.x - HALF, p.x + HALF)
        ax.set_ylim(p.y - HALF, p.y + HALF)
        ax.set_xlabel("SVY21 easting (m)")
        ax.set_ylabel("SVY21 northing (m)")
        ax.set_title(title + "\nscreening estimate for a hypothetical source, not AERMOD", fontsize=10)
        ax.legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(config.FIGURES / f"dispersion_{fname}_{year}.png", dpi=110)
        plt.close(fig)
    # tornado
    s2 = sdf[sdf["case"] != "base case"].copy()
    s2 = s2.reindex(s2["max_1h_land_change_pct"].abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(s2["case"], s2["max_1h_land_change_pct"], height=0.6,
            color=np.where(s2["max_1h_land_change_pct"] > 0, ps.CAT[1], ps.CAT[0]))
    ax.axvline(0, color=ps.TEXT2, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlabel("change in the highest 1-hour concentration on land (%)")
    ax.set_title("One-at-a-time sensitivity, %d meteorology (500 m grid)" % year, fontsize=10)
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"dispersion_sensitivity_{year}.png", dpi=110)
    plt.close(fig)
    print("dispersion done in %.0f s" % (time.time() - t0), summary["max_1h_land"], summary["annual_mean_land_max"])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else config.DISPERSION_YEAR)
