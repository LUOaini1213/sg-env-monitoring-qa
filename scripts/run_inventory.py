"""Build the structured emissions inventory for Singapore and its cross-checks.

Writes data/inventory/singapore_inventory.csv (every row labelled), results/inventory/* and
results/figures/inventory_*.png. Needs `python scripts/fetch_data.py edgar datasets`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from envqa import config, inventory as inv, util  # noqa: E402

OUT = config.RESULTS / "inventory"
ACCESSED = "2026-11-18"
YEARS = range(2015, 2023)
LB = 453.59237  # g per lb
CAPACITY_FACTOR = 0.8  # ASSUMPTION for the hypothetical unit's annual operation
GRID_POLLUTANTS = ("SO2", "NOx", "PM2.5")
# EDGAR country-table sectors grouped like the published 2007 SO2 inventory categories
NEA_MAP = {"refineries": ["1.A.1.bc"], "power stations": ["1.A.1.a"], "shipping": ["1.A.3.d"],
           "other industries": ["1.A.2", "2.A.1", "2.A.2", "2.A.3", "2.B", "2.C", "4.C"],
           "motor vehicles": ["1.A.3.b_noRES", "1.A.3.b_RES"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # ---------------------------------------------------------------- A. EDGAR country table (REAL)
    tables = {p: inv.read_country_table(p) for p in inv.POLLUTANTS}
    for p, t in tables.items():
        sg = t[(t["country"] == "SGP") & (t["year"].isin(list(YEARS) + ([2007] if p == "SO2" else [])))]
        for _, r in sg.iterrows():
            rows.append({
                "pollutant": p, "sector_code": r["sector_code"], "sector_name": r["sector_name"],
                "fossil_bio": r["fossil_bio"], "year": int(r["year"]), "value": float(r["value_kt"]) * 1000,
                "unit": "t/yr", "spatial_scope": "national total, excluding international aviation and shipping",
                "method": "EDGAR country table: activity data x technology-specific emission factors",
                "source": inv.EDGAR_REF, "source_url": inv.EDGAR_URL, "accessed": ACCESSED, "label": "REAL",
                "note": "taken as published (kt converted to t)"})
    # ---------------------------------------------------------------- B. EDGAR grid sums (DERIVED)
    land = inv.land_boundary()
    grid_rows, frac = [], None
    grids = {}
    for p in GRID_POLLUTANTS:
        for sec in inv.GRID_SECTORS:
            for year in ((2022, 2019) if (p == "SO2" and sec in ("TOTALS", "TNR_Ship")) else (2022,)):
                try:
                    da = inv.read_grid(p, sec, year)
                except (FileNotFoundError, KeyError):
                    continue
                if frac is None:
                    frac = inv.cell_land_fraction(da, land)
                grids[(p, sec, year)] = da
                tot = float(da.sum())
                on_land = float((da * frac).sum())
                for scope, val, how in (
                        ("Singapore domain, all cells", tot, "sum of all cells of the domain"),
                        ("Singapore domain, land share", on_land, "sum of cell emissions x cell land fraction")):
                    rows.append({
                        "pollutant": p, "sector_code": sec, "sector_name": inv.GRID_SECTORS[sec], "fossil_bio": "all",
                        "year": year, "value": val, "unit": "t/yr", "spatial_scope": scope,
                        "method": "EDGAR 0.1-degree grid, " + how + " (cell centres 1.15-1.45 N, 103.55-104.05 E; "
                                  "land fraction from the URA Master Plan 2019 region boundary)",
                        "source": inv.EDGAR_REF + "; URA MP2019 region boundary (Singapore Open Data Licence)",
                        "source_url": inv.EDGAR_URL, "accessed": ACCESSED, "label": "DERIVED",
                        "note": "land share assumes emissions are uniform within a cell"})
                grid_rows.append({"pollutant": p, "sector": sec, "year": year, "domain_t": tot, "land_t": on_land})
    # ---------------------------------------------------------------- C. published figures (REAL)
    pub = pd.read_csv(config.DATA / "inputs" / "published_figures.csv")
    for _, r in pub[pub["unit"] == "t/yr"].iterrows():
        rows.append({"pollutant": r["pollutant"], "sector_code": "NEA:" + r["category"], "sector_name": r["category"],
                     "fossil_bio": "all", "year": int(r["year"]), "value": float(r["value"]), "unit": "t/yr",
                     "spatial_scope": "national inventory (scope of shipping not stated)",
                     "method": "published inventory figure", "source": r["source"], "source_url": r["url"],
                     "accessed": r["accessed"], "label": r["label"], "note": r["note"]})
    # ---------------------------------------------------------------- D. hypothetical unit (ASSUMPTION)
    src = pd.read_csv(config.DATA / "inputs" / "hypothetical_source.csv").set_index("parameter")["value"]
    fuel = float(src["fuel_input"])
    ef = pub.set_index("figure_id")["value"]
    hours = 8760 * CAPACITY_FACTOR
    for pol, fid in (("NOx", "AP42-NOX-LP"), ("SO2", "AP42-SO2-NG"), ("PM2.5", "AP42-PM-NG")):
        t_yr = float(ef[fid]) * fuel * hours * LB / 1e6
        rows.append({"pollutant": pol, "sector_code": "HYPOTHETICAL", "sector_name": "hypothetical gas-turbine unit",
                     "fossil_bio": "fossil", "year": 2024, "value": t_yr, "unit": "t/yr",
                     "spatial_scope": "single hypothetical point source (not a real facility)",
                     "method": f"AP-42 factor x {fuel:g} MMBtu/h x 8760 h x capacity factor {CAPACITY_FACTOR}",
                     "source": "US EPA AP-42 Section 3.1 (04/00); unit size and operation assumed",
                     "source_url": "https://www.epa.gov/sites/default/files/2020-10/documents/c03s01.pdf",
                     "accessed": ACCESSED, "label": "ASSUMPTION",
                     "note": "illustrates the emission-factor method; used as the dispersion source term"})
    df = pd.DataFrame(rows)
    df.insert(0, "row_id", [f"INV{i:05d}" for i in range(1, len(df) + 1)])
    util.write_csv(df, config.DATA / "inventory" / "singapore_inventory.csv", float_format="%.10g")

    # ---------------------------------------------------------------- summaries and cross-checks
    sgp = df[(df["label"] == "REAL") & df["source"].str.startswith("EC-JRC")]
    nat = sgp[sgp["year"] == 2022].groupby("pollutant")["value"].sum()
    nat2019 = sgp[sgp["year"] == 2019].groupby("pollutant")["value"].sum()
    so2_2022 = sgp[(sgp["pollutant"] == "SO2") & (sgp["year"] == 2022)].groupby("sector_name")["value"].sum()
    so2_share = (so2_2022 / so2_2022.sum()).sort_values(ascending=False)
    # EDGAR 2007 vs published 2007 SO2 by category
    e07 = sgp[(sgp["pollutant"] == "SO2") & (sgp["year"] == 2007)]
    comp = []
    for cat, codes in NEA_MAP.items():
        e = float(e07[e07["sector_code"].isin(codes)]["value"].sum())
        n = float(pub[(pub["category"] == cat)]["value"].iloc[0])
        comp.append({"category": cat, "nea_2007_t": n, "edgar_2007_t": e, "edgar_over_nea": e / n if n else np.nan})
    ctot_e = float(e07["value"].sum())
    ctot_n = float(pub[pub["category"] == "total"]["value"].iloc[0])
    comp.append({"category": "total", "nea_2007_t": ctot_n, "edgar_2007_t": ctot_e, "edgar_over_nea": ctot_e / ctot_n})
    comp = pd.DataFrame(comp)
    util.write_csv(comp, OUT / "so2_2007_edgar_vs_published.csv", float_format="%.10g")
    g = pd.DataFrame(grid_rows)
    util.write_csv(g, OUT / "grid_domain_sums.csv", float_format="%.10g")
    gi = g.set_index(["pollutant", "sector", "year"])
    hyp = df[df["sector_code"] == "HYPOTHETICAL"].set_index("pollutant")["value"]
    summary = {
        "edgar_national_2022_t": nat.to_dict(), "edgar_national_2019_t": nat2019.to_dict(),
        "so2_2022_sector_shares": so2_share.to_dict(),
        "so2_2022_national_t": float(nat["SO2"]),
        "so2_2007_edgar_t": ctot_e, "so2_2007_published_t": ctot_n, "so2_2007_ratio": ctot_e / ctot_n,
        "domain_so2_2022_t": float(gi.loc[("SO2", "TOTALS", 2022), "domain_t"]),
        "domain_so2_2022_ship_t": float(gi.loc[("SO2", "TNR_Ship", 2022), "domain_t"]),
        "domain_so2_2019_ship_t": float(gi.loc[("SO2", "TNR_Ship", 2019), "domain_t"]),
        "domain_so2_2019_t": float(gi.loc[("SO2", "TOTALS", 2019), "domain_t"]),
        "domain_nox_2022_t": float(gi.loc[("NOx", "TOTALS", 2022), "domain_t"]),
        "domain_nox_2022_ship_t": float(gi.loc[("NOx", "TNR_Ship", 2022), "domain_t"]),
        "domain_pm25_2022_t": float(gi.loc[("PM2.5", "TOTALS", 2022), "domain_t"]),
        "land_so2_2022_t": float(gi.loc[("SO2", "TOTALS", 2022), "land_t"]),
        "hypothetical_nox_t": float(hyp["NOx"]), "hypothetical_nox_share_of_national_2022": float(hyp["NOx"] / nat["NOx"]),
        "capacity_factor": CAPACITY_FACTOR,
        "inventory_rows": int(len(df)), "rows_by_label": df["label"].value_counts().to_dict(),
        "domain_cells": int(frac.size), "domain_land_cells_any": int((frac > 0).sum()),
        "domain_land_area_share": float(frac.mean()),
    }
    land_cats = comp[comp["category"].isin(["refineries", "power stations", "other industries", "motor vehicles"])]
    summary["so2_2007_land_sources_ratio"] = float(land_cats["edgar_2007_t"].sum() / land_cats["nea_2007_t"].sum())
    summary["so2_2007_land_sources_published_t"] = float(land_cats["nea_2007_t"].sum())
    summary["domain_so2_ship_share_2022"] = summary["domain_so2_2022_ship_t"] / summary["domain_so2_2022_t"]
    summary["domain_so2_ship_change_2019_2022"] = summary["domain_so2_2022_ship_t"] / summary["domain_so2_2019_ship_t"] - 1
    summary["domain_over_national_so2_2022"] = summary["domain_so2_2022_t"] / summary["so2_2022_national_t"]
    util.write_json(summary, OUT / "summary.json")

    # ---------------------------------------------------------------- figures
    from envqa import plotstyle as ps
    ps.apply()
    da = grids[("SO2", "TOTALS", 2022)]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    lon = da["lon"].values
    lat = da["lat"].values
    mesh = ax.pcolormesh(np.r_[lon - 0.05, lon[-1] + 0.05], np.r_[lat - 0.05, lat[-1] + 0.05],
                         np.log10(np.maximum(da.values, 1.0)), cmap=ps.SEQ, shading="flat")
    land.to_crs(4326).boundary.plot(ax=ax, color=ps.CAT[1], linewidth=0.7)
    ax.grid(False)
    fig.colorbar(mesh, ax=ax, label="log10 t SO2 per cell, 2022")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title("EDGAR v8.1 SO2, all sectors, 0.1-degree cells around Singapore (2022)", fontsize=10)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "inventory_so2_grid_2022.png", dpi=110)
    plt.close(fig)
    print(summary)


if __name__ == "__main__":
    main()
