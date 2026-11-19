"""Emissions inventory for Singapore from EDGAR v8.1 (EU JRC, CC BY 4.0) plus published figures.

Every row of the inventory table carries: source, year, pollutant, sector, value and unit, the
method used to obtain it, the spatial scope, and a provenance label (REAL, DERIVED, ASSUMPTION,
ILLUSTRATIVE). See docs/data_dictionary.md for the column definitions.
"""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

from . import config

EDGAR_URL = "https://edgar.jrc.ec.europa.eu/dataset_ap81"
EDGAR_REF = "EC-JRC, EDGAR v8.1 air pollutants (1970-2022), August 2024, CC BY 4.0"
POLLUTANTS = ("SO2", "NOx", "CO", "NMVOC", "NH3", "PM10", "PM2.5", "BC", "OC")
TABLE_FILE = {"SO2": "EDGAR_SO2_1970_2022_v2.zip", "PM2.5": "EDGAR_PM25_1970_2022.zip"}
GRID_SECTORS = {
    "TOTALS": "all sectors", "ENE": "power industry", "REF_TRF": "oil refineries and transformation",
    "IND": "combustion for manufacturing", "TRO": "road transport", "TNR_Ship": "shipping",
    "RCO": "residential and commercial combustion", "PRO_FFF": "fuel exploitation", "CHE": "chemical processes",
}
# Singapore domain for grid sums: 0.1-degree cells with centres 1.15-1.45 N, 103.55-104.05 E
DOMAIN = {"lat": (1.10, 1.50), "lon": (103.50, 104.10)}


def table_path(pollutant: str) -> Path:
    name = TABLE_FILE.get(pollutant, f"EDGAR_{pollutant}_1970_2022.zip")
    return config.CACHE / "edgar_v81" / "tables" / name


def read_country_table(pollutant: str, countries=("SGP", "SEA", "AIR")) -> pd.DataFrame:
    """Sector rows of the 'IPCC 2006' sheet for the given country codes, long format (kt/yr)."""
    z = zipfile.ZipFile(table_path(pollutant))
    xname = [n for n in z.namelist() if n.endswith(".xlsx")][0]
    df = pd.read_excel(io.BytesIO(z.read(xname)), sheet_name="IPCC 2006", header=9)
    df = df[df["Country_code_A3"].isin(countries)]
    years = [c for c in df.columns if str(c).startswith("Y_")]
    long = df.melt(id_vars=["Country_code_A3", "Name", "ipcc_code_2006_for_standard_report",
                            "ipcc_code_2006_for_standard_report_name", "Substance", "fossil_bio"],
                   value_vars=years, var_name="year", value_name="value_kt")
    long["year"] = long["year"].str[2:].astype(int)
    long = long.rename(columns={"Country_code_A3": "country", "ipcc_code_2006_for_standard_report": "sector_code",
                                "ipcc_code_2006_for_standard_report_name": "sector_name", "Substance": "pollutant"})
    long["pollutant"] = pollutant
    return long.dropna(subset=["value_kt"])


def read_grid(pollutant: str, sector: str, year: int) -> xr.DataArray:
    """Annual emissions (tonnes per 0.1-degree cell) for the Singapore domain."""
    f = config.CACHE / "edgar_v81" / "grids" / f"v8.1_FT2022_AP_{pollutant}_{year}_{sector}_emi_nc.zip"
    z = zipfile.ZipFile(f)
    nc = [n for n in z.namelist() if n.endswith(".nc")][0]
    with tempfile.TemporaryDirectory() as d:
        p = z.extract(nc, d)
        with xr.open_dataset(p) as ds:
            da = ds["emissions"].sel(lat=slice(*DOMAIN["lat"]), lon=slice(*DOMAIN["lon"])).load()
            da.attrs = dict(ds["emissions"].attrs)
    return da


def cell_land_fraction(da: xr.DataArray, land: gpd.GeoDataFrame) -> xr.DataArray:
    """Share of each 0.1-degree cell's area that lies inside the land polygons (SVY21 areas)."""
    shape = land.to_crs(3414).union_all()
    frac = np.zeros((da.sizes["lat"], da.sizes["lon"]))
    cells = []
    for i, la in enumerate(da["lat"].values):
        for j, lo in enumerate(da["lon"].values):
            cells.append((i, j, box(lo - 0.05, la - 0.05, lo + 0.05, la + 0.05)))
    g = gpd.GeoSeries([c[2] for c in cells], crs=4326).to_crs(3414)
    for (i, j, _), geom in zip(cells, g):
        frac[i, j] = geom.intersection(shape).area / geom.area
    return xr.DataArray(frac, coords={"lat": da["lat"], "lon": da["lon"]}, dims=("lat", "lon"))


def land_boundary() -> gpd.GeoDataFrame:
    return gpd.read_file(config.CACHE / "datagov_datasets" / "mp2019_region_boundary.geojson")
