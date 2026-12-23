# Methods note

A short account of how each result is produced, in the order the pipeline runs. Code references
are to `src/envqa/` unless stated.

## 1. Data acquisition (`fetch.py`, `scripts/fetch_data.py`)

All downloads go to a cache outside the repository with a manifest (URL, size, SHA-256, time).

**API quirks found while fetching.** The data.gov.sg v1 `date` query returns readings from 00:01 to
23:59, so the 00:00 hourly air-quality reading of every day is missing from day queries; it is
fetched with a `date_time` query, which sometimes returns an older reading instead (logged as
`FEED_STALE`). The v2 API has the 00:00 reading but is rate-limited and returns 1-minute weather in
pages of 25 readings, so v1 is used. NOAA no longer serves the 2026 ISD file at the old path.

## 2. Air monitoring QA (`air.py`, `qaflags.py`, `airqa.py`, `scripts/run_air_qa.py`)

1. **Timestamps.** The archive is read in file order with every field as text. Timestamps are parsed
   strictly; unparseable, duplicated and out-of-order rows are flagged, and a row is repaired only
   when its two neighbours are exactly two hours apart, which leaves one possible slot.
2. **Two channels.** The repaired archive and the real-time feed are put on regular hourly indexes and
   compared cell by cell.
3. **Rule flags** (thresholds in [qa_flags.md](qa_flags.md)), all causal.
4. **Labels.**
   - *Revisions:* a feed reading that differs from the archive by at least 10 ug/m3 (fixed before the
     first run; 5 and 20 reported as sensitivity).
   - *Haze episodes:* dates from NEA advisories and news reports, labelled by the author
     (`data/events_air.csv`).
   - *Synthetic faults:* 40 of each type injected with a fixed seed into the archive's held-out years,
     at least 24 h apart and away from the labelled episodes: spike (x3-6 plus 30-80 ug/m3, 1 h),
     stuck value (8-24 h), offset (+20-40 ug/m3, 24-72 h), drift (0 rising to +30-60 ug/m3 over
     72-168 h), copy of another region (24-72 h), zero (6-12 h).
5. **Detectors** (`detectors.py`).
   - *Rule baseline:* union of the value flags.
   - *Robust z + CUSUM:* for each region, the log1p value minus the median of the other regions;
     standardised by its trailing 30-day median and 1.4826 x median absolute deviation (both
     shifted by one hour, scale floored at 0.05); flag |z| > k, or a two-sided CUSUM of the clipped
     z (reference 1, decision interval h) for persistent offsets. k and h chosen by F1 on the
     training years (to the end of 2018).
   - *Isolation forest:* features per region-hour (spatial z, temporal z, level, hourly change,
     run lengths of repeated and copied values, hour of day); fitted on training cells; threshold =
     the training-score quantile with the best training F1.
   - *Gradient boosting (supervised):* the same features plus region; fitted on revision labels of
     2016-2017, threshold chosen on 2018, applied unchanged to 2019 onward.
6. **Episode detectors.** Rule: NEA's 1-hour PM2.5 Band II (above 55 ug/m3) in at least three regions.
   CUSUM: one-sided CUSUM of log(1 + regional median) minus log(1 + its trailing 30-day median),
   tuned on the training episodes for highest recall, then fewest false alarms, then shortest delay.
   Alarm episodes are runs of alarm hours; an episode overlapping [documented start - 72 h,
   documented end] is a detection, otherwise a false alarm.
7. **PSI table consistency.** For each pollutant the published sub-index I (rounded) implies a
   concentration interval [inv(I - 0.5), inv(I + 0.5)] through NEA's breakpoints; the published
   concentration c (rounded to its resolution) stands for [c - step/2, c + step/2]; the two must
   overlap. Also PSI = largest sub-index, and the published 24-h PM2.5 against the mean of the last
   24 hourly feed values.
8. **Validation.** Calendar-year means of the five regions against NEA's published annual means.

Evaluation: cell-level precision, recall and F1; runs of consecutive labelled cells give detection
counts and delays (hours from the start of the run to the first flag). Two checks on the ranking, for
air and water: a paired bootstrap of the F1 gain over the rule baseline that resamples whole months (air)
or days (water), and the isolation forest repeated with ten random seeds.

## 3. Meteorology (`met.py`, `isd.py`, `solar.py`, `stability.py`, `scripts/run_met.py`)

Hourly means from 1-minute data where at least 75% of readings are present (scalar mean speed,
unit-vector mean direction, sum of 5-minute rain). The dispersion station is Banyan Road (S117);
missing hours are filled from other stations in order of their hourly wind-speed correlation with
S117. Changi Airport METARs (NOAA ISD) give total cloud cover (largest layer amount, METAR summation
rule) and ceiling (lowest layer of 5/8 or more). Solar elevation follows NOAA's general solar
position equations. Stability classes follow Turner's method as tabulated in US EPA
EPA-454/R-99-005 (Tables 6-4 to 6-6), with wind speed in whole knots and class G merged into F.

## 4. Dispersion screening (`dispersion.py`, `verification.py`, `scripts/run_dispersion.py`)

Steady-state Gaussian plume with the ISC3 algorithms used by SCREEN3: power-law wind profile to
stack height (minimum 1 m/s), stack-tip downwash, Briggs buoyancy and momentum flux, final rise for
unstable/neutral and stable air, distance-dependent rise for buoyancy-induced dispersion, rural
Pasquill-Gifford (ISC3 curve fits) or urban Briggs/McElroy-Pooler coefficients, buoyancy-induced
dispersion, ground and mixing-lid reflections (SCREEN3 mixing height 320 x u10, at least plume
height + 1 m; unlimited in stable air). Hourly winds below 1 m/s are set to 1 m/s. Receptors: a
regular grid in SVY21 (EPSG:3414) around the source, with a land mask from the URA boundary. The
same code reproduces the SCREEN3 and Turner examples (`results/dispersion/verification.csv`).
Sensitivity: one parameter at a time on a coarser grid.

## 5. Emissions inventory (`inventory.py`, `scripts/run_inventory.py`)

EDGAR v8.1 national sector rows for Singapore are copied as published (kt to t). Grid sums use the
0.1-degree cells with centres 1.15-1.45 N and 103.55-104.05 E; each cell's land fraction is the
share of its area inside the URA boundary (computed in SVY21). The published 2007 SO2 categories
are compared with EDGAR's 2007 sectors (refining 1.A.1.bc, power 1.A.1.a, shipping 1.A.3.d,
industry 1.A.2, 2.x and 4.C, road transport 1.A.3.b). The hypothetical unit uses AP-42 factors per
unit of heat input times the assumed fuel input and operating hours.

## 6. Water quality (`water.py`, `scripts/run_water_qa.py`)

The clock is rebuilt to be strictly increasing (the daylight-saving fall-back is removed). Rule
flags as in [qa_flags.md](qa_flags.md). Detectors: rule baseline (any range or rate flag on a
quality variable); robust z (largest absolute deviation of a quality variable from its trailing
30-minute median, divided by 1.4826 x its trailing one-day median absolute deviation, floored at
the variable's resolution); isolation forest on deviations, changes and 10-minute spread, fitted
on development rows outside events. Each detector may keep a flag on for 0-60 minutes. All settings
are chosen by the official point-wise F1 on the development period (before 21 Sep 2016); the
remainder is used for scoring only.

## 7. Report, tests and mutation testing

`report.py` renders the README from `docs/README.template.md` and `results/`. Tests run offline on
fixtures; core expected values are worked out by hand in the test files or come from the published
examples. `scripts/mutation_test.py` plants one bug at a time in the core modules, runs the suite
without the README/snapshot tests, and records whether a test failed.
