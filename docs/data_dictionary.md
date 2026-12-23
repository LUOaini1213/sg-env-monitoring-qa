# Data dictionary

Times are Singapore time (UTC+8) unless stated, tz-naive in all files. Hourly values are
hour-ending: the value stamped 13:00 covers 12:00-13:00. "Cache" means the raw-download folder
outside git (default `~/.cache/sg-env-monitoring-qa`, override with `SGENV_CACHE`).

## Raw inputs (cache, not committed)

### NEA archive: `datagov_datasets/historical_1hr_pm25.csv`, `historical_24hr_psi.csv`

| Column | Type | Unit | Notes |
|---|---|---|---|
| `1hr_pm25` / `24hr_psi` | text | - | timestamp, day-first `d/m/yyyy H:MM`, hour-ending; the hour ending at midnight is written as the next day's `0:00` |
| `north`, `south`, `east`, `west`, `central` | integer | ug/m3 (PM2.5) or index (PSI) | regional value; NEA does not publish which stations make up a region |

### NEA real-time feed: `datagov_v1/pm25/`, `datagov_v1/psi/` (gzip JSON, one file per day plus `T0000` for the 00:00 reading)

| Field | Unit | Notes |
|---|---|---|
| `items[].timestamp` | ISO 8601 with +08:00 | reading time (hour-ending) |
| `items[].update_timestamp` | ISO 8601 | publication time; used for the `FEED_LATE` check |
| `pm25_one_hourly` | ug/m3 | 1-hour PM2.5 per region |
| `psi_twenty_four_hourly` | index | PSI = largest sub-index (NEA) |
| `pm25_twenty_four_hourly`, `pm10_twenty_four_hourly` | ug/m3 | 24-hour means |
| `so2_twenty_four_hourly` | ug/m3 | 24-hour mean |
| `o3_eight_hour_max` | ug/m3 | 8-hour mean (maximum) |
| `co_eight_hour_max` | mg/m3 | 8-hour mean (maximum); whole numbers from November 2023 (see `PRECISION`) |
| `no2_one_hour_max` | ug/m3 | 1-hour maximum; no sub-index below 1130 ug/m3 |
| `*_sub_index` | index | per pollutant |
| `psi_three_hourly` | index | early 2016 only (discontinued) |

Regions: `north`, `south`, `east`, `west`, `central`, plus `national` in the PSI table.

### Annual statistics: `datagov_datasets/annual_*.csv`

`year` and one value column: PM2.5 annual mean, NO2 annual mean (every year listed twice), SO2
maximum 24-h mean, PM10 99th percentile of 24-h means, O3 maximum 8-h mean (ug/m3), CO maximum 8-h
mean (mg/m3).

### Station weather: `datagov_v1/<variable>/` (one gzip JSON per day, readings every minute)

| Variable | Reading type (as published) | Unit | Notes |
|---|---|---|---|
| `air-temperature` | DBT 1M F | degC | 1-minute |
| `relative-humidity` | RH 1M F | % | 1-minute |
| `wind-speed` | Wind Speed AVG(S)10M M1M | knots | 10-minute mean reported every minute |
| `wind-direction` | Wind Dir AVG (S) 10M M1M | degrees from north | 10-minute mean reported every minute |
| `rainfall` | TB1 Rainfall 5 Minute Total F | mm | 5-minute total |

### NOAA ISD, Changi Airport (`noaa_isd/486980-99999-<year>.gz`)

Fixed-width records; fields used: date/time (UTC), report type (`FM-15` METAR, `FM-12` SYNOP),
wind direction and speed (m/s x 10), ceiling height (m; 22000 = unlimited), air temperature, the
sky-cover layers `GA1`-`GA6` (coverage code 00-10, base height in m) and `GF1` total coverage.
Coverage codes map to tenths of sky: 02 (FEW) 3/10, 04 (SCT) 5/10, 07 (BKN) 9/10, 08 (OVC) 10/10.

### GECCO 2018 (`gecco2018/1_gecco2018_water_quality.csv`)

| Column | Unit | Notes |
|---|---|---|
| `Time` | local time, Germany | jumps back one hour at the end of daylight saving |
| `Tp` | degC | water temperature (operational) |
| `Cl`, `Cl_2` | mg/L | chlorine dioxide, two sensors |
| `pH` | - | |
| `Redox` | mV | redox potential |
| `Leit` | uS/cm | electrical conductivity |
| `Trueb` | NTU | turbidity |
| `Fm`, `Fm_2` | m3/h | flow rates (operational) |
| `EVENT` | boolean | organiser label |

### EDGAR v8.1 (`edgar_v81/tables/*.zip`, `edgar_v81/grids/*.zip`)

Country tables: sheet `IPCC 2006`, columns `Country_code_A3`, `ipcc_code_2006_for_standard_report`,
`..._name`, `Substance`, `fossil_bio`, `Y_1970` ... `Y_2022` in Gg (= kt) per year; `SEA` and `AIR`
are international shipping and aviation. Grids: NetCDF variable `emissions`, tonnes per
0.1-degree cell per year, cell centres at x.x5 degrees.

## Committed inputs

| File | Columns |
|---|---|
| `data/events_air.csv` | `event_id`, `start_date`, `end_date` (inclusive dates), `period` (train/test), `confidence`, `basis` (what the records say), `sources` (space-separated URLs) |
| `data/inputs/hypothetical_source.csv` | `parameter`, `value`, `unit`, `label`, `source`, `note` |
| `data/inputs/published_figures.csv` | `figure_id`, `pollutant`, `year`, `category`, `value`, `unit`, `source`, `url`, `accessed`, `label`, `note` |
| `data/provenance.csv` | `input_id`, `input`, `where`, `label`, `used_for`, `source`, `licence`, `note` |

## Derived data (committed)

### `data/derived/pm25_daily_by_region.csv`

`date`, then `<region>_mean`, `<region>_max` (ug/m3) and `<region>_count` (hours) for each region,
from the repaired archive.

### `data/derived/met_hourly_<year>.csv`

| Column | Unit | Notes |
|---|---|---|
| `hour_ending` | local time | |
| `station_used` | - | station supplying wind and temperature for that hour |
| `wind_speed` | m/s | hourly mean of the 1-minute values (at least 45 of 60 present) |
| `wind_dir` | degrees | unit-vector mean direction |
| `temp_c` | degC | |
| `solar_altitude_deg` | degrees | at mid-hour |
| `night` | boolean | Turner's night: one hour before sunset to one hour after sunrise |
| `stability`, `stability_isd_ceiling` | 1-6 = A-F | Turner class with the ceiling from the Changi cloud layers (used) and from NCEI's ceiling field (sensitivity); the hourly cloud data themselves are not committed (NOAA terms, see [sources.md](sources.md)) |
| `rain_mm` | mm | primary station |

### `data/inventory/singapore_inventory.csv`

| Column | Meaning |
|---|---|
| `row_id` | stable identifier |
| `pollutant` | SO2, NOx, CO, NMVOC, NH3, PM10, PM2.5, BC, OC (EDGAR naming) |
| `sector_code`, `sector_name` | IPCC 2006 code (EDGAR tables), EDGAR grid sector code, `NEA:<category>` or `HYPOTHETICAL` |
| `fossil_bio` | EDGAR split; `all` where not split |
| `year` | inventory year |
| `value`, `unit` | t/yr |
| `spatial_scope` | national total, Singapore domain (all cells or land share), or single source |
| `method` | how the value was obtained |
| `source`, `source_url`, `accessed` | citation |
| `label` | REAL, DERIVED or ASSUMPTION |
| `note` | caveats |

## Results (committed)

| File | Content |
|---|---|
| `results/air/summary.json` | channel comparison, rule thresholds, chosen detector settings |
| `results/air/timestamp_repairs.csv` | each repaired archive row and whether the feed confirms it |
| `results/air/revisions_by_year.csv`, `largest_revisions.csv` | feed-vs-archive differences |
| `results/air/fault_detection_revisions.csv` | per method and period: confusion counts, precision, recall, F1, revision runs caught, median delay, flag rate |
| `results/air/f1_gain_over_rule.csv`, `results/water/f1_gain_over_rule.csv` | held-out F1 minus the rule baseline's, with a 95% paired block-bootstrap interval (blocks: months for air, days for water) |
| `results/air/iforest_seeds.csv`, `results/water/iforest_seeds.csv` | isolation forest refitted, retuned and scored with ten random seeds |
| `results/air/synthetic_faults_*.csv` | injected faults and detection by type |
| `results/air/episode_*.csv`, `tuning_*.csv` | episode detection and tuning grids |
| `results/air/psi_consistency.json` | PSI table checks and precision changes |
| `results/air/annual_mean_validation.csv` | computed vs published annual means |
| `results/met/*` | station completeness, stability frequencies, haze wind sectors |
| `results/dispersion/*` | verification table, receptor grid (ug/m3), summary, sensitivity |
| `results/inventory/*` | summaries and the 2007 comparison |
| `results/water/*` | QA flag counts, tuning grids, event detection |
| `results/audit/*_flag_log.csv.gz` | every flag (columns below) |
| `results/mutation_report.json`, `results/test_summary.json` | mutation testing and test count |

### Audit log columns

`flag_id`, `dataset`, `stage` (archive, feed, met, water), `method` (rule or detector name),
`rule_version`, `series` (region, station, variable or `*`), `timestamp`, `code` (see
[qa_flags.md](qa_flags.md)), `value`, `reference` (what it was compared with), `threshold`,
`action`, `detail`.
