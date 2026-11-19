# QA flag definitions

Every flag the pipeline can raise, what it means, the rule and its threshold, and what happens to
the flagged value. The codes are defined in `src/envqa/qaflags.py` (`FLAGS`); a test fails if this
page and the code disagree. All value flags are causal: the flag at time t uses only data at or
before t, so the same rules can run on a live feed.

Actions written to the audit log (`results/audit/*.csv.gz`, one row per flag):

| Action | Meaning |
|---|---|
| repaired | timestamp replaced by the one its neighbours imply; the original text is kept in the log |
| excluded | row or reading not used (unparseable timestamp, stale feed response) |
| review | kept and flagged for a person to look at |
| recorded | informational (missing value, gap, late publication) |

## Timestamp and feed flags

| Code | Name | Rule | Action |
|---|---|---|---|
| `TS_UNPARSEABLE` | timestamp unparseable | text does not match the file's format (archive: day/month/year hour:minute) | excluded, then repaired if possible |
| `TS_DUPLICATE` | duplicate timestamp | the same timestamp on more than one row; both rows are flagged | review |
| `TS_ORDER` | timestamp out of order | not later than the latest earlier timestamp (duplicates excluded) | review, then repaired if possible |
| `TS_REPAIRED` | timestamp repaired | a candidate row (unparseable, out of order, or the copy of a duplicate that does not follow its predecessor by one step) gets the slot between its neighbours, only if they are exactly two steps apart | repaired |
| `TS_GAP` | missing timestamp | an expected step has no row (after repairs) | recorded |
| `TS_BACKWARD` | clock moved backwards | a minutely clock jumps back (daylight-saving fall-back in GECCO) | review; a strictly increasing clock is rebuilt |
| `FEED_STALE` | stale reading | a `date_time` query for 00:00 returned a reading stamped earlier | excluded |
| `FEED_LATE` | late publication | publication time minus reading time above 120 minutes | recorded |

## Value flags

| Code | Name | Rule and threshold (air PM2.5, hourly) | Rule and threshold (water, 1-minute) | Action |
|---|---|---|---|---|
| `MISSING` | missing value | cell empty on a regular time index | same | recorded |
| `RANGE` | out of range | outside [0, 1000] ug/m3 (monitor range) | outside plausible drinking-water limits: Tp 0-30 degC, Cl and Cl_2 0-1 mg/L, pH 6-9.5, Redox 200-1000 mV, Leit 50-1000 uS/cm, Trueb 0-5 NTU, flows 0-5000 m3/h | review |
| `RATE` | rate of change | absolute change from the previous hour above 60 ug/m3 | above 5 x the 99.9th percentile of the absolute 1-minute change in development data outside events | review |
| `FLAT` | flat line | the same value for 8 or more consecutive hours | the same value for 240 minutes on a quality variable | review |
| `REGION_DEV` | inter-region inconsistency | absolute difference from the median of the other regions above max(40 ug/m3, 1.5 x that median), with at least 3 other regions present | not used | review |
| `REGION_COPY` | copied series | exactly equal to another region for 24 or more consecutive hours | not used | review |
| `SUBINDEX` | sub-index inconsistent | the interval implied by the published sub-index (+/- 0.5) does not overlap the published concentration +/- half its resolution | - | review |
| `PSI_MAX` | PSI not the largest sub-index | published PSI differs from the largest published sub-index by more than 0.5 | - | review |
| `AVG24` | 24-h mean inconsistent | published 24-h PM2.5 differs from the mean of the last 24 hourly feed values by more than 5 ug/m3 | - | review |
| `PRECISION` | precision change | the monthly share of whole-number values of a metric jumps by more than 50 percentage points against the previous three months; per-row `SUBINDEX` checks for that metric are suspended from that month | - | review (logged once) |

Weather (1-minute station data, `src/envqa/met.py`): `RANGE` with air temperature 15-40 degC,
relative humidity 20-100 %, wind speed 0-80 knots, direction 0-360 degrees, rainfall 0-40 mm per
5 minutes; `FLAT` for 360 identical readings (6 hours) of temperature, humidity, wind speed or
direction; `REGION_DEV` for temperature more than 5 degC from the median of the other stations.

## Detector flags

| Code | Name | Meaning |
|---|---|---|
| `DETECTOR` | detector flag | a cell flagged by a statistical or machine-learning detector; the `method` column names it (robust z + CUSUM, isolation forest, gradient boosting, or the water detectors) |
| `EPISODE_ALARM` | episode alarm | an hour in which a pollution-episode detector (NEA band rule or CUSUM) is in alarm |

Detector settings are chosen on training data only and recorded in `results/air/summary.json` and
`results/water/summary.json`; the method note explains each detector.

## Why these thresholds

The air thresholds were fixed before the first run from the physical range of the monitors and
the size of hour-to-hour changes that ordinary weather produces; they were not tuned on the labels.
The water rate limits are derived from the development period only (5 x the 99.9th percentile of
ordinary changes), so the held-out period plays no part. Thresholds are QA settings, not
regulatory limits.
