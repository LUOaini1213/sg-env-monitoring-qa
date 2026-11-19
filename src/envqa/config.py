"""Paths and study constants. Raw downloads are cached outside the repository."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
DOCS = ROOT / "docs"
FIXTURES = ROOT / "tests" / "fixtures"

# Raw cache: never inside the git work tree.
CACHE = Path(os.environ.get("SGENV_CACHE", Path.home() / ".cache" / "sg-env-monitoring-qa"))

REGIONS = ("north", "south", "east", "west", "central")

# Study periods (inclusive dates, Singapore time).
HIST_START = "2014-04-01"  # first day of the data.gov.sg "Historical 1-hr PM2.5" archive
HIST_END = "2026-09-30"    # last day of that archive when it was downloaded
API_START = "2016-02-01"   # the v1 real-time API returns nothing earlier
API_END = "2026-09-30"

# Detector development / evaluation split (calendar years).
TRAIN_YEARS = (2014, 2015, 2016, 2017)   # model fitting and tuning
TEST_YEARS = tuple(range(2018, 2027))    # held out: never used for fitting or tuning

# Weather (1-minute station data) is pulled for these windows only (volume).
MET_WINDOWS = (
    ("2019-01-01", "2019-12-31"),  # haze year
    ("2023-09-01", "2023-10-31"),  # 2023 haze season
    ("2024-01-01", "2024-12-31"),  # dispersion screening year
)
DISPERSION_YEAR = 2024
CHANGI_ISD_ID = "486980-99999"  # NOAA ISD identifier, Singapore Changi Airport (WSSS)
ISD_YEARS = tuple(range(2014, 2026))  # the 2026 file is not published under /pub/data/noaa (HTTP 404)

SGT = "Asia/Singapore"
