"""Download every raw input into the cache (outside git). Re-running skips files already cached.

    python scripts/fetch_data.py datasets   # data.gov.sg CSV downloads (archive, annual statistics, boundaries)
    python scripts/fetch_data.py air-api    # v1 real-time pm25 + psi, every day, plus the 00:00 readings
    python scripts/fetch_data.py met        # v1 1-minute weather for the windows in config.MET_WINDOWS
    python scripts/fetch_data.py isd        # NOAA ISD, Changi Airport
    python scripts/fetch_data.py edgar      # EDGAR v8.1 air pollutants: country tables + 2022 grids
    python scripts/fetch_data.py gecco      # GECCO 2018 drinking-water quality data (Zenodo)
    python scripts/fetch_data.py all
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from envqa import config, fetch  # noqa: E402

DATASETS = {
    # name: data.gov.sg dataset id
    "historical_1hr_pm25": "d_6c0d5fc34838b12472475fdb73c0af29",
    "historical_24hr_psi": "d_b4cf557f8750260d229c49fd768e11ed",
    "annual_pm25_mean": "d_397fe8de643aea9927bdee32e49307ff",
    "annual_no2_mean": "d_88dcbdd26f7adbb5a469491378abfedc",
    "annual_so2_max24h": "d_ec484d9610a22c57fa873b14f9baa57a",
    "annual_pm10_p99_24h": "d_dc29ecdc06f1f2b42c3dd06dd1ab8e6b",
    "annual_o3_max8h": "d_12e90ff1178704ebd56dc2fff04eef56",
    "annual_co_max8h": "d_fdf8b7d640136ddd3bf461abf33d9b40",
}
WEATHER = ("air-temperature", "relative-humidity", "wind-speed", "wind-direction", "rainfall")

EDGAR = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets/v81_FT2022_AP_new/"
EDGAR_TABLES = ["EDGAR_BC_1970_2022.zip", "EDGAR_CO_1970_2022.zip", "EDGAR_NH3_1970_2022.zip",
                "EDGAR_NMVOC_1970_2022.zip", "EDGAR_NOx_1970_2022.zip", "EDGAR_OC_1970_2022.zip",
                "EDGAR_PM10_1970_2022.zip", "EDGAR_PM25_1970_2022.zip", "EDGAR_SO2_1970_2022_v2.zip"]
EDGAR_GRID_SUBSTANCES = {"SO2": "SO2", "NOx": "NOx", "PM2.5": "PM2.5"}
EDGAR_GRID_SECTORS = ["TOTALS", "ENE", "REF_TRF", "IND", "TRO", "TNR_Ship", "RCO", "PRO_FFF", "CHE"]
EDGAR_GRID_YEAR = 2022

ZENODO_GECCO = "https://zenodo.org/api/records/3884398/files/"
GECCO_FILES = ["1_gecco2018_water_quality.csv", "3_Rules_GECCO_Industrial_Challenge_2018.pdf",
               "2_CallForParticipation_GECCO_Industrial_Challenge_2018.pdf"]


GEO_DATASETS = {
    # URA Master Plan 2019 region boundary (no sea), for map outlines
    "mp2019_region_boundary": "d_bf4d24df9129d5a8ff8cf82e20959ee0",
}


def do_datasets():
    for name, did in DATASETS.items():
        p = fetch.fetch_dataset(did, name)
        print(name, p, p.stat().st_size)
    for name, did in GEO_DATASETS.items():
        p = fetch.fetch_dataset(did, name, ext=".geojson")
        print(name, p, p.stat().st_size)


def do_air_api():
    for ep in ("pm25", "psi"):
        recs = fetch.fetch_v1_range(ep, config.API_START, config.API_END, midnight=True, workers=3)
        bad = [r for r in recs if r["status"] not in (200, "cached")]
        print(ep, len(recs), "requests;", len(bad), "non-200")


def do_met():
    for start, end in config.MET_WINDOWS:
        for ep in WEATHER:
            recs = fetch.fetch_v1_range(ep, start, end, midnight=False, workers=4, log_every=50)
            bad = [r for r in recs if r["status"] not in (200, "cached")]
            print(ep, start, end, len(recs), "requests;", len(bad), "non-200", flush=True)


def do_isd():
    for y in config.ISD_YEARS:
        url = f"https://www.ncei.noaa.gov/pub/data/noaa/{y}/{config.CHANGI_ISD_ID}-{y}.gz"
        p = fetch.fetch_url(url, f"{config.CHANGI_ISD_ID}-{y}.gz", "noaa_isd")
        print(y, p.stat().st_size)


def do_edgar():
    for f in EDGAR_TABLES:
        p = fetch.fetch_url(EDGAR + f, f"tables/{f}", "edgar_v81")
        print(f, p.stat().st_size)
    wanted = [(sub, folder, sec, EDGAR_GRID_YEAR) for sub, folder in EDGAR_GRID_SUBSTANCES.items()
              for sec in EDGAR_GRID_SECTORS]
    # 2019 SO2 grids: before the IMO 2020 0.5% sulphur limit for marine fuel
    wanted += [("SO2", "SO2", sec, 2019) for sec in ("TOTALS", "TNR_Ship")]
    for sub, folder, sec, year in wanted:
        f = f"v8.1_FT2022_AP_{sub}_{year}_{sec}_emi_nc.zip"
        try:
            p = fetch.fetch_url(f"{EDGAR}{folder}/{sec}/emi_nc/{f}", f"grids/{f}", "edgar_v81")
            print(f, p.stat().st_size, flush=True)
        except Exception as e:  # not every sector exists for every substance
            print("missing", f, e, flush=True)
    fetch.fetch_url(EDGAR + "copyright.txt", "copyright.txt", "edgar_v81")


def do_gecco():
    for f in GECCO_FILES:
        p = fetch.fetch_url(ZENODO_GECCO + f + "/content", f, "gecco2018")
        print(f, p.stat().st_size, fetch.sha256_file(p))


def main(argv):
    what = argv[1] if len(argv) > 1 else "all"
    steps = {"datasets": do_datasets, "air-api": do_air_api, "met": do_met, "isd": do_isd,
             "edgar": do_edgar, "gecco": do_gecco}
    if what == "all":
        for f in steps.values():
            f()
    else:
        steps[what]()


if __name__ == "__main__":
    main(sys.argv)
