# Test fixtures

| File | Label | What it is |
|---|---|---|
| `archive_pm25_excerpt.csv` | REAL | 72 rows of NEA's "Historical 1-hr PM2.5" archive (data.gov.sg, Singapore Open Data Licence) in file order, around its four timestamp errors |
| `gecco_dst_excerpt.csv` | REAL | 180 rows of the GECCO 2018 water-quality data (Zenodo, CC BY 4.0) around the daylight-saving clock change of 30 Oct 2016 |
| `v1_pm25_2019-09-14.json` | REAL | one day of the data.gov.sg v1 `pm25` feed as downloaded |
| `v1_pm25_2019-09-15T0000.json` | REAL | the 00:00 reading of the next day (date_time query) |

All other test inputs (ISD records, minute series, plume cases, event tables) are SYNTHETIC and
built inside the tests; their expected values are worked out by hand in the test files or taken
from published examples (SCREEN3 user's guide, Turner's workbook, NEA's PSI note).
