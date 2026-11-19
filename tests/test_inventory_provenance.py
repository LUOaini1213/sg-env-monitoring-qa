"""Inventory arithmetic by hand, GIS land fractions, and the labels on every committed input row."""
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from envqa import config, inventory

LABELS = {"REAL", "DERIVED", "ASSUMPTION", "ILLUSTRATIVE", "SYNTHETIC"}


def test_emission_factor_arithmetic_by_hand():
    # AP-42 lean-premix NOx 0.099 lb/MMBtu x 1000 MMBtu/h = 99 lb/h = 99 * 453.592 g / 3600 s = 12.474 g/s
    src = pd.read_csv(config.DATA / "inputs" / "hypothetical_source.csv").set_index("parameter")
    assert float(src.loc["nox_emission_rate", "value"]) == pytest.approx(12.474, abs=0.005)
    assert src.loc["nox_emission_rate", "label"] == "DERIVED"
    # annual: 99 lb/h x 8760 h x 0.8 = 693,792 lb x 0.45359237 kg/lb = 314,699 kg = 314.70 t
    inv = pd.read_csv(config.DATA / "inventory" / "singapore_inventory.csv")
    hyp = inv[(inv["sector_code"] == "HYPOTHETICAL") & (inv["pollutant"] == "NOx")]
    assert float(hyp["value"].iloc[0]) == pytest.approx(314.70, abs=0.01)


def test_published_categories_add_up():
    pub = pd.read_csv(config.DATA / "inputs" / "published_figures.csv")
    nea = pub[pub["figure_id"].str.startswith("NEA2007")].set_index("category")["value"]
    # 77,453 + 40,330 + 28,026 + 4,009 + 992 = 150,810 t
    assert nea.drop("total").sum() == pytest.approx(nea["total"]) == pytest.approx(150810)


def test_cell_land_fraction_half_cell():
    import geopandas as gpd
    from shapely.geometry import box
    # one 0.1-degree cell centred at 1.25 N, 103.75 E; land = its western half
    da = xr.DataArray(np.zeros((1, 1)), coords={"lat": [1.25], "lon": [103.75]}, dims=("lat", "lon"))
    land = gpd.GeoDataFrame(geometry=[box(103.70, 1.20, 103.75, 1.30)], crs=4326)
    f = inventory.cell_land_fraction(da, land)
    assert float(f.values[0, 0]) == pytest.approx(0.5, abs=0.005)
    whole = gpd.GeoDataFrame(geometry=[box(103.6, 1.1, 103.9, 1.4)], crs=4326)
    assert float(inventory.cell_land_fraction(da, whole).values[0, 0]) == pytest.approx(1.0, abs=1e-9)


def test_inventory_rows_are_labelled_and_cited():
    inv = pd.read_csv(config.DATA / "inventory" / "singapore_inventory.csv")
    need = {"row_id", "pollutant", "sector_code", "sector_name", "fossil_bio", "year", "value", "unit",
            "spatial_scope", "method", "source", "source_url", "accessed", "label", "note"}
    assert need <= set(inv.columns)
    assert set(inv["label"]) <= LABELS
    assert inv["row_id"].is_unique
    assert (inv["value"] >= 0).all() and set(inv["unit"]) == {"t/yr"}
    real = inv[inv["label"] == "REAL"]
    assert real["source_url"].str.startswith("http").all()
    assert real["accessed"].astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    for col in ("source", "method", "spatial_scope"):
        assert inv[col].notna().all()


def test_edgar_country_rows_match_the_published_total():
    # the sector rows for Singapore must add up to EDGAR's own national total for that year
    # (the TOTALS BY COUNTRY sheet gives 53.857019 kt of SO2 in 2022)
    inv = pd.read_csv(config.DATA / "inventory" / "singapore_inventory.csv")
    so2 = inv[(inv["pollutant"] == "SO2") & (inv["year"] == 2022) & inv["source"].str.startswith("EC-JRC")
              & inv["spatial_scope"].str.startswith("national")]
    assert so2["value"].sum() == pytest.approx(53857.02, rel=1e-6)


def test_provenance_table():
    prov = pd.read_csv(config.DATA / "provenance.csv")
    assert prov["input_id"].is_unique
    assert set(prov["label"]) <= LABELS
    assert set(prov["label"]) == LABELS          # every label is used at least once
    assert prov["source"].notna().all() and prov["used_for"].notna().all()
    for f in ("hypothetical_source.csv", "published_figures.csv"):
        t = pd.read_csv(config.DATA / "inputs" / f)
        assert set(t["label"]) <= LABELS


def test_events_have_sources_and_valid_dates():
    ev = pd.read_csv(config.DATA / "events_air.csv", comment="#")
    assert ev["event_id"].is_unique
    s, e = pd.to_datetime(ev["start_date"]), pd.to_datetime(ev["end_date"])
    assert (e >= s).all()
    assert ev["sources"].str.contains("https://").all()
    assert set(ev["confidence"]) <= {"high", "medium"}
    url = re.compile(r"https?://\S+")
    assert all(len(url.findall(x)) >= 1 for x in ev["sources"])
