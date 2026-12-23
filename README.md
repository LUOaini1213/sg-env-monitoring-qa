# sg-env-monitoring-qa

Quality assurance of Singapore's public air-quality and weather data, a structured emissions inventory, Gaussian plume screening for a hypothetical stack, and event detection on a public drinking-water data set.

> **Read this first.** This is a personal portfolio project on public data, built with AI assistance: an AI assistant drafted much of the code and text. The checks behind it are the tests, the verification against published examples and the mutation testing described below. It uses data that NEA and other agencies publish, but it is not affiliated with or endorsed by NEA, PUB or any other agency, and it is not an official analysis. The haze-episode labels were made by the author from public records. The dispersion part is a screening calculation for a hypothetical source that does not exist; it is not AERMOD and not a compliance assessment. Every number in this README is written by `scripts/render_readme.py` from the files in [`results/`](results/); a test fails if any number here cannot be found there.

<!-- README.md is generated from docs/README.template.md. Do not edit README.md by hand. -->

## What it does

- **Air monitoring QA.** Hourly regional PM2.5 from NEA's archive (2014-04-01 to 2026-09-30) and from the real-time feed, plus the full PSI table. Documented rule flags (range, rate of change, flat line, inter-region consistency, copied series, gaps, timestamp problems, internal consistency of the PSI table), a robust-statistics detector and two machine-learning detectors, all compared with the rule baseline on labels built from public records. Every flag goes to an audit log.
- **Water quality QA.** The same kind of flags and detectors on the GECCO 2018 drinking-water data, scored on its event labels.
- **Emissions inventory.** EDGAR national and gridded emissions for Singapore, a cross-check against a published national SO2 inventory, and an emission-factor estimate for the hypothetical source; every row carries a source, year, method and provenance label.
- **Dispersion screening.** A Gaussian plume model with Pasquill-Gifford stability classes and Briggs plume rise, verified against the published SCREEN3 and Turner worked examples, run with a year of real Singapore weather over a GIS receptor grid, with a sensitivity analysis.
- **Documentation.** A [data dictionary](docs/data_dictionary.md), the [QA flag definitions](docs/qa_flags.md) and a [methods note](docs/methods.md).

## Headline results

- **The official archive has repairable timestamp errors.** 1 unparseable timestamp and 6 rows sharing duplicated timestamps (among them a 12-hour clock slip and a date that did not roll over at midnight); all 4 misplaced rows were repaired from their neighbours, and the real-time feed confirms 1 of the repairs (it has no reading for the other 3).
- **The real-time feed is revised later.** Of 448,751 region-hours in both channels, 98.6% are identical; 997 readings were later changed by at least 10 ug/m3, the largest from 214 to 18 ug/m3 (west, 2020-12-10 12:00). The feed also misses 3.7% of hours.
- **Most revisions cannot be predicted from the live data.** On the held-out years no detector is reliably better than the rule baseline (F1 0.063): the highest, the isolation forest, reaches 0.088, a gain of 0.025 with a 95% interval of -0.015 to 0.061. The robust detector lost most of its skill outside the training years (F1 0.242 in training, 0.077 held out). On injected synthetic faults the methods work and complement each other: rule flags plus the robust detector catch at least 97.5% of every fault type.
- **A simple band rule catches every labelled haze episode.** NEA's own 1-hour PM2.5 band (Band II, in at least three regions; nothing tuned) caught 7 of 7, first alarm between -58 and +11 h from the documented start (negative = earlier). Alarms outside the labelled episodes ran at 6.94 per year in the training years and 0.65 in the held-out years. The tuned CUSUM caught 2 of the 3 held-out episodes.
- **The archive reproduces NEA's published annual means** within 0.48 ug/m3 in each of 11 full years (2015 to 2025).
- **The plume code reproduces the published examples.** 58 of 58 checks pass: 42 against SCREEN3's printed output, 15 against Turner's workbook and one against NEA's PSI example; SCREEN3's printed values are matched within 0.13%.
- **Water quality.** On the held-out part of GECCO 2018 the rule baseline scores an official F1 of 0.465 and catches 16 of 22 events with 0.50 false alarm episodes per day. The isolation forest is not reliably better: over 10 random seeds its F1 runs from 0.278 to 0.491 (median 0.413).
- **Inventory.** EDGAR puts Singapore's 2022 SO2 at 53.9 kt; for 2007, its land-based sources add up to 1.30 times those of the published national inventory, and the split between refineries and power stations differs a lot. In-domain shipping SO2 fell by 62% between the 2019 and 2022 grids.
- **Dispersion.** For the hypothetical 12.47 g/s NOx stack, the highest 1-hour concentration on land in a year of hourly weather is 17.7 ug/m3 (9% of the 1-hour NO2 target if all NOx were NO2), close to the SCREEN-style worst case of 17.5 ug/m3.

## Air monitoring data QA

### Data

Two public channels carry the same NEA measurements: the **archive** (data.gov.sg "Historical 1-hr PM2.5" and "Historical 24-hr PSI", one CSV each) and the **real-time feed** (data.gov.sg v1 API, one document per day). The feed's day query never returns the 00:00 reading, so it is fetched separately (72 of those calls returned an older reading instead). Raw files stay in a cache outside git; daily aggregates are committed in [`data/derived/`](data/derived/).

### Timestamp problems in the archive

[`results/air/timestamp_repairs.csv`](results/air/timestamp_repairs.csv) lists each repair: a malformed ISO-style stamp, a noon reading stamped 00:00, a midnight reading that kept the previous day's date, and a duplicated hour. A row is repaired only when its neighbours leave exactly one free slot. The 109,584 rows then form a gap-free hourly series.

### Real-time feed against the archive

| | |
|---|---|
| Region-hours present in both | 448,751 |
| Identical | 98.6% |
| Changed later by at least 5 / 10 / 20 ug/m3 | 2,493 / 997 / 226 |
| Hours missing from the feed (from March 2016) | 3,445 of 92,784 |
| Publication delay, median / 99th percentile | 6.3 / 26.3 min |
| Readings published more than two hours / one day late | 404 / 131 |
| 24-h PSI, archive vs feed: identical | 97.3% of 449,285 (2,995 differ by more than five points) |

A reading that NEA later changed by at least 10 ug/m3 is used as a label for "unreliable in real time" (threshold fixed before the first run; sensitivity below). This is the only public record of which live readings were wrong, and it is imperfect: a revision may also come from re-processing rather than a fault.

![Largest revision](results/figures/air_largest_revision.png)

### Rule flags

Thresholds were set before looking at any results: rate of change above 60 ug/m3 in an hour, the same value for 8 hours, a region more than max(40 ug/m3, 1.5 x) away from the median of the other regions, and a region identical to another for 24 hours. Counts per channel are in [`results/air/rule_flag_counts.csv`](results/air/rule_flag_counts.csv). The archive contains 20 runs (626 region-hours) in which one region exactly repeats another for a day or more, which looks like substituted data rather than measurements.

### Detectors against the revisions

Everything from 2019-01-01 on is held out: no setting was chosen on it (what was added after its scores were seen is listed under [Limitations](#limitations)); the years before it are for fitting and tuning. The robust detector flags |z| > 4.0 on the difference from the median of the other regions (median/MAD z-score on a trailing 30-day window) plus a CUSUM for persistent offsets; the isolation forest flags scores above the 99.7th percentile of its training scores; the gradient-boosting model is trained on the revision labels of the first two years and its threshold chosen on the third.

| Method | Precision | Recall | F1 | Revision runs caught | Flags per thousand readings |
|---|---|---|---|---|---|
| rule baseline | 0.078 | 0.053 | 0.063 | 27 of 376 | 1.37 |
| robust z + CUSUM | 0.078 | 0.076 | 0.077 | 30 of 376 | 1.95 |
| rule + robust (union) | 0.066 | 0.104 | 0.081 | 44 of 376 | 3.18 |
| isolation forest | 0.085 | 0.092 | 0.088 | 42 of 376 | 2.19 |
| gradient boosting (supervised) | 0.024 | 0.079 | 0.037 | 40 of 376 | 6.56 |

What the numbers say:

- No method is shown to beat the rule baseline. A paired bootstrap over the 93 held-out months gives a 95% interval that includes zero for every method's F1 gain over the rule baseline ([`results/air/f1_gain_over_rule.csv`](results/air/f1_gain_over_rule.csv)). The table shows the isolation forest with random seed zero; over 10 seeds its F1 runs from 0.066 to 0.093 ([`results/air/iforest_seeds.csv`](results/air/iforest_seeds.csv)).
- All methods are weak here. A revision is visible in real time only when the value is odd compared with the other regions or its own recent past; most revisions are small corrections of ordinary-looking values.
- The supervised model overfits: on the held-out years it raises 6.6 flags per thousand readings (against 10.8 in training) at 2.4% precision.
- The result depends on the label threshold, so all three are reported:

| Method | F1, revision >= 5 ug/m3 | F1, revision >= 10 ug/m3 | F1, revision >= 20 ug/m3 |
|---|---|---|---|
| gradient boosting (supervised) | 0.030 | 0.037 | 0.034 |
| isolation forest | 0.071 | 0.088 | 0.079 |
| robust z + CUSUM | 0.042 | 0.077 | 0.108 |
| rule + robust (union) | 0.074 | 0.081 | 0.077 |
| rule baseline | 0.062 | 0.063 | 0.070 |

### Synthetic faults (injected, clearly synthetic)

40 faults of each type were injected at random into the archive's held-out years, away from the labelled haze episodes (spike, stuck value, offset, slow drift, copy of another region, drop to zero). Each cell is faults found / faults injected (median hours from fault start to first flag):

| Method | copy | drift | offset | spike | stuck | zero |
|---|---|---|---|---|---|---|
| rule baseline | 39/40 (23 h) | 37/40 (82 h) | 22/40 (10 h) | 40/40 (0 h) | 40/40 (6 h) | 25/40 (7 h) |
| robust z + CUSUM | 5/40 (5 h) | 40/40 (43 h) | 39/40 (2 h) | 39/40 (0 h) | 1/40 (4 h) | 40/40 (0 h) |
| rule + robust (union) | 40/40 (23 h) | 40/40 (42 h) | 39/40 (2 h) | 40/40 (0 h) | 40/40 (6 h) | 40/40 (0 h) |
| isolation forest | 32/40 (18 h) | 1/40 (25 h) | 23/40 (0 h) | 40/40 (0 h) | 39/40 (5 h) | 40/40 (0 h) |
| gradient boosting (supervised) | 7/40 (20 h) | 40/40 (60 h) | 37/40 (0 h) | 40/40 (0 h) | 1/40 (3 h) | 40/40 (0 h) |

Rules catch stuck and copied values that the statistical detectors cannot see; the robust detector catches offsets and drifts much sooner. Running both is the practical answer.

### Haze episodes

Episodes were labelled by the author from NEA haze advisories and news reports ([`data/events_air.csv`](data/events_air.csv) gives the dates, evidence and links). An alarm up to 72 h before the documented start counts as early detection (negative delay). The CUSUM (k = 0.7, h = 8.0 on the log ratio to a trailing 30-day median) was tuned on the training episodes only.

| Method | Period | Events detected | False alarms per year | Median delay (h) |
|---|---|---|---|---|
| NEA band rule (>55 in 3+ regions) | train | 4 of 4 | 6.94 | 5 |
| NEA band rule (>55 in 3+ regions) | test | 3 of 3 | 0.65 | -14 |
| robust CUSUM | train | 4 of 4 | 0.63 | 22 |
| robust CUSUM | test | 2 of 3 | 0.13 | 64 |

| Episode | Documented dates | Period | Band rule delay (h) | CUSUM delay (h) |
|---|---|---|---|---|
| H2014-09 | 2014-09-15 to 2014-09-21 | train | 0 | 97 |
| H2014-10 | 2014-10-06 to 2014-10-07 | train | 11 | 25 |
| H2015-09 | 2015-09-10 to 2015-10-29 | train | -58 | 20 |
| H2016-08 | 2016-08-26 to 2016-08-26 | train | 10 | 13 |
| H2019-09 | 2019-09-10 to 2019-09-24 | test | -25 | 117 |
| H2023-10 | 2023-10-07 to 2023-10-07 | test | -5 | 11 |
| H2026-09 | 2026-09-04 to 2026-09-30 | test | -14 | missed |

The band rule finds every episode, and earlier than the CUSUM. The CUSUM raises fewer false alarms (0.13 against 0.65 per year held out, 0.63 against 6.94 in training) but misses slow-onset haze: when PM2.5 has been creeping up for weeks, its trailing baseline rises with it.

![September 2019 haze](results/figures/air_haze_2019.png)

### Do the fault flags reject real haze data?

During the held-out haze episodes the rule baseline flags 0.08% of readings (outside haze: 0.14%), the robust detector 0.61% (outside: 0.19%) and the supervised model 4.01%, while only 0.12% of those readings were later revised. Uneven haze across regions looks like a sensor fault to a spatial detector, so its flags during an episode need a person to review them before any data are removed.

### Internal consistency of the PSI table

Each published sub-index implies a concentration interval; it should overlap the published concentration once both roundings are allowed for.

| Check | Period | Readings | Consistent | Off by more than one step |
|---|---|---|---|---|
| pm25_sub_index vs published pm25_twenty_four_hourly | all | 449,285 | 91.7% | 0 |
| pm10_sub_index vs published pm10_twenty_four_hourly | all | 449,285 | 99.7% | 0 |
| so2_sub_index vs published so2_twenty_four_hourly | all | 449,285 | 99.9% | 194 |
| co_sub_index vs published co_eight_hour_max | before 2023-11 | 322,745 | 100.0% | 0 |
| co_sub_index vs published co_eight_hour_max | from 2023-11 | 126,450 | 0.7% | 125,617 |
| o3_sub_index vs published o3_eight_hour_max | all | 449,195 | 100.0% | 0 |
| PSI vs max sub-index | regions | 449,285 | 100.0% | - |
| PSI vs max sub-index | national | 64,549 | 86.6% | - |
| 24-h PM2.5 vs mean of last 24 hourly values (|diff| > 5) | all | 405,579 | 100.0% | - |

- From 2023-11 the feed's 8-hour CO values are whole numbers (97.0% of them), so they no longer match the sub-index; the per-row check is suspended from that month and the change is logged once.
- The "national" PSI was below the largest national sub-index in 8,658 hours between 2020-03-17 and 2021-03-30 (median gap 13 points). All regional rows are consistent.
- NEA's annual NO2 table on data.gov.sg contains every year twice (26 duplicate rows out of 52).

### Validation against NEA's annual statistics

The mean of the five regional annual means matches NEA's published annual PM2.5 mean within 0.48 ug/m3 in every full year from 2015 to 2025 ([`results/air/annual_mean_validation.csv`](results/air/annual_mean_validation.csv)); NEA publishes whole numbers, so this is agreement within rounding.

### Wind direction during haze

Using the matching weather data, hours with a regional-median PM2.5 above 37.5 ug/m3 came mostly with winds from the east and south-east: E and SE together carried 76% of such hours in September 2019 (248 hours) and SE alone 60% in the 2023 window (40 hours); 0 high hours came from the west or north-west. This is a screening direction analysis, not source apportionment ([`results/met/haze_wind_cpf.csv`](results/met/haze_wind_cpf.csv)).

## Water quality: GECCO 2018

One-minute measurements from a German drinking-water supplier (139,566 rows, 2016-08-03 to 2016-11-08): chlorine dioxide at two sensors, pH, redox potential, conductivity, turbidity, plus temperature and two flows. The organisers marked 51 events; their rules say most events were simulated and imputed into the real series, so the labels test detection of realistic patterns, not of real incidents.

QA findings: the clock is local time and jumps back an hour at 2016-10-30 02:00 (end of daylight saving), producing 120 rows with repeated local times; the pipeline rebuilds a strictly increasing clock and logs it. 1,044 rows have no measurements. Conductivity is reported in whole uS/cm and can sit on one value for hours, so the flat-line rule flags 17,814 conductivity minutes; these are review items, not proven faults.

Detectors were tuned on the development period (29 events, before 2016-09-21) and scored on the rest (22 events, 730 event minutes):

| Method | Precision | Recall | F1 (official metric) | Events caught | Median delay (min) | False alarm episodes per day |
|---|---|---|---|---|---|---|
| rule baseline (range + rate of change) | 0.454 | 0.475 | 0.465 | 16 of 22 | 0 | 0.50 |
| robust z | 0.600 | 0.238 | 0.341 | 6 of 22 | 14 | 2.09 |
| isolation forest | 0.392 | 0.608 | 0.477 | 22 of 22 | 0 | 5.74 |

The table shows the isolation forest with random seed zero, and its result depends on the seed. Of 10 seeds, 5 catch every held-out event at 5.74 to 6.03 false alarm episodes per day; the other 5 catch 15 or 16 events and score F1 0.278 to 0.375, below the rule baseline ([`results/water/iforest_seeds.csv`](results/water/iforest_seeds.csv)). The development F1 does not tell the two groups apart (0.657 to 0.672 for all seeds), so the forest cannot be called better than the rules; even for seed zero the 95% interval of the F1 gain is -0.122 to 0.222. The robust z-score overfits the development events (F1 0.674 there, 0.341 held out).

![Water events](results/figures/water_events_example.png)

## Emissions inventory

[`data/inventory/singapore_inventory.csv`](data/inventory/singapore_inventory.csv) has 1,296 rows (1,235 REAL, 58 DERIVED, 3 ASSUMPTION), each with pollutant, sector, year, value, unit, spatial scope, method, source, link, access date and a note.

- **National totals (EDGAR, 2022):** SO2 53.9 kt, NOx 106.2 kt, PM2.5 10.9 kt, NMVOC 175.2 kt, CO 88.0 kt. Largest SO2 sectors: petroleum refining 35%; manufacturing industries and construction 32%; main activity electricity and heat production 26%. These totals exclude international shipping and aviation.
- **Cross-check with a published inventory.** NEA's 2007 SO2 inventory (read from a third-party reproduction; the original page was not found) gives 150.8 kt; EDGAR's 2007 total is 160.5 kt. The match of totals hides a different split:

| Category | Published 2007 (t) | EDGAR 2007 (t) | EDGAR / published |
|---|---|---|---|
| refineries | 77,453 | 55,745 | 0.72 |
| power stations | 40,330 | 92,108 | 2.28 |
| shipping | 28,026 | 0 | 0.00 |
| other industries | 4,009 | 11,649 | 2.91 |
| motor vehicles | 992 | 240 | 0.24 |
| total | 150,810 | 160,528 | 1.06 |

  EDGAR's national total for 2007 contains no shipping (international shipping is booked separately), so the fair comparison is land-based sources: EDGAR is 1.30 times the published 122.8 kt.
- **Gridded view.** Summing EDGAR's 24 0.1-degree cells around Singapore gives 110.8 kt of SO2 in 2022, 2.1 times the national total, because the box includes shipping lanes and parts of Johor and the Riau Islands; shipping is 19% of it. Weighting cells by their land share inside Singapore's boundary gives 38.6 kt. In-domain shipping SO2 fell from 57.2 kt (2019) to 21.5 kt (2022), in line with the IMO's global limit on sulphur in marine fuel, which took effect between the two years.
- **Emission-factor estimate.** The hypothetical gas turbine (AP-42 lean-premix factor, assumed fuel input and operating hours) emits 315 t of NOx a year, 0.30% of EDGAR's national NOx.

![EDGAR SO2 grid](results/figures/inventory_so2_grid_2022.png)

## Dispersion screening (hypothetical stack, not AERMOD)

### Meteorology

Hourly wind and temperature come from the Banyan Road station on Jurong Island (8,215 hours), with nearby stations filling gaps in the order of their correlation; 96.0% of hours are usable. Stability classes follow Turner's method with Changi Airport cloud cover and ceiling (NOAA ISD) and the sun's elevation: A 8%, B 24%, C 9%, D 3%, E 16%, F 40%. Light winds (mean 1.90 m/s; 16% of hours below 1 m/s) make E and F common (56%).

Met QA findings: the Upper Changi Road North wind sensor reported in only 8.8% of hours in the dispersion year (its thermometer 99.2%); where it did report (in the earlier year) its wind matched the Changi Airport observations (r = 0.93 over 8,498 hours, means 2.87 and 2.90 m/s). NCEI's ceiling field agrees with the ceiling rebuilt from the reported cloud layers in only 68% of hours; using it would change 5.9% of stability classes.

### Verification

[`results/dispersion/verification.csv`](results/dispersion/verification.csv): 42 values printed in the SCREEN3 user's guide (buoyancy and momentum flux, stable and unstable plume rise, wind profile, stack-tip downwash, dispersion coefficients with buoyancy-induced dispersion, mixing heights and concentrations with lid reflections) and 15 values from Turner's workbook. SCREEN3's values, printed to about four significant figures, are matched within 0.13%; the answers to Turner's 3 concentration problems, given to two significant figures, match at that precision; sigmas read from his graphs agree with the ISC3 curve fits within 3.7%. Unit tests repeat the key cases with hand-worked numbers.

### Results

6,561 receptors on a 250 m grid within 10 km of the stack (2,583 on land, from the URA boundary), 8,435 hours, urban dispersion coefficients:

| | |
|---|---|
| Highest 1-hour NOx on land | 17.7 ug/m3, 4.6 km from the stack at 221 degrees; that hour had stability class F and a wind of 0.64 m/s (2024-10-21 22:00) |
| Highest 99.9th-percentile 1-hour value on land | 17.3 ug/m3 |
| Highest annual mean on land | 0.88 ug/m3, 2.3 km from the stack |
| Share of the NO2 targets (if NOx = NO2) | 1-hour: 9%; annual: 2.2% |
| SCREEN-style worst case (fixed stability and wind combinations) | 17.5 ug/m3 (class E, 1.0 m/s, 4.6 km) |

The urban option models class F as E (as SCREEN3 does) and winds below 1 m/s as 1 m/s, so the highest values come from calm nights in every direction: the map of the yearly maximum is a ring a few kilometres out.

![Maximum 1-hour](results/figures/dispersion_max1h_2024.png)

### Sensitivity

One-at-a-time changes on a coarser grid (base case: 17.7 ug/m3 highest 1-hour, 0.86 ug/m3 highest annual mean). The largest effect on the 1-hour peak: stack diameter -20% (+25%). Rural coefficients barely move the peak but change the annual mean by -72%.

| Case | Highest 1-h on land (ug/m3) | Change (1-h) | Highest annual mean on land (ug/m3) | Change (annual) |
|---|---|---|---|---|
| stack height -20% (48 m) | 20.8 | +18% | 1.04 | +20% |
| stack height +20% (72 m) | 15.1 | -15% | 0.73 | -15% |
| exit velocity -20% | 19.7 | +11% | 0.99 | +15% |
| exit velocity +20% | 16.1 | -9% | 0.77 | -11% |
| stack diameter -20% | 22.1 | +25% | 1.13 | +31% |
| stack diameter +20% | 14.6 | -18% | 0.68 | -22% |
| exit temperature -20 K | 20.3 | +15% | 1.02 | +18% |
| exit temperature +20 K | 15.9 | -10% | 0.76 | -12% |
| wind speed x0.8 | 19.7 | +11% | 0.95 | +9% |
| wind speed x1.2 | 16.1 | -9% | 0.78 | -10% |
| stability one class more unstable | 17.7 | +0% | 0.89 | +3% |
| stability one class more stable | 17.7 | +0% | 0.80 | -8% |
| mixing height x0.5 | 17.7 | +0% | 0.99 | +14% |
| mixing height x2 | 17.7 | +0% | 0.70 | -19% |
| no mixing lid | 17.7 | +0% | 0.68 | -21% |
| rural dispersion (Pasquill-Gifford) | 17.6 | -1% | 0.24 | -72% |
| no stack-tip downwash | 17.7 | +0% | 0.86 | +0% |
| gradual plume rise in the concentration | 19.9 | +12% | 0.98 | +13% |
| meteorological year 2019 | 17.6 | -1% | 1.13 | +31% |

Some cases show no change for a reason: the 1-hour peak occurs at night in stable air, where the mixing lid does not apply and the urban option already merges class F into E; the exit velocity is always well above the stack-height wind, so stack-tip downwash never applies.

## Provenance

Every input carries a label (22 inputs: 12 REAL, 4 DERIVED, 3 ASSUMPTION, 1 ILLUSTRATIVE, 2 SYNTHETIC). REAL = taken from a public source; DERIVED = computed from REAL inputs by this project; ASSUMPTION = chosen by the author; ILLUSTRATIVE = a placeholder that shows how something works; SYNTHETIC = generated data.

| ID | Input | Label | Used for | Source |
|---|---|---|---|---|
| P01 | NEA hourly regional PM2.5 archive (Apr 2014 - Sep 2026) | REAL | air QA, episode detection, revision labels, annual validation | data.gov.sg dataset d_6c0d5fc34838b12472475fdb73c0af29 (NEA) |
| P02 | NEA 24-hr PSI archive (Apr 2014 - Sep 2026) | REAL | cross-check of the real-time PSI | data.gov.sg dataset d_b4cf557f8750260d229c49fd768e11ed (NEA) |
| P03 | NEA real-time feed: pm25 and psi endpoints (Feb 2016 - Sep 2026) | REAL | feed QA, detectors, PSI consistency | data.gov.sg v1 real-time API (NEA) |
| P04 | NEA annual air pollutant statistics (six tables) | REAL | validation of computed annual means; duplicate-row check | data.gov.sg (NEA) |
| P05 | Station weather, 1-minute (2019, Sep-Oct 2023, 2024) | REAL | met QA, dispersion meteorology, wind-sector analysis | data.gov.sg v1 real-time API (NEA) |
| P06 | Changi Airport surface observations (ISD, 2014-2025) | REAL | cloud cover and ceiling for stability classes, wind cross-check | NOAA NCEI Integrated Surface Database |
| P07 | URA Master Plan 2019 region boundary (no sea) | REAL | land mask for receptors, inventory land fractions, maps | data.gov.sg dataset d_bf4d24df9129d5a8ff8cf82e20959ee0 (URA) |
| P08 | EDGAR v8.1 air pollutant country tables and 0.1-degree grids | REAL | emissions inventory | EC-JRC EDGAR v8.1 (2024) |
| P09 | Published 2007 SO2 inventory by category | REAL | cross-check of EDGAR | NEA table as reproduced on a third-party blog |
| P10 | US EPA AP-42 gas-turbine emission factors | REAL | emission rate of the hypothetical source | US EPA AP-42 (stationary gas turbines section) |
| P11 | GECCO 2018 drinking-water quality data with event labels | REAL | water QA and event detection | Zenodo DOI 10.5281/zenodo.3884398 |
| P12 | Published worked examples (SCREEN3 guide; Turner 1970; NEA PSI note) | REAL | verification of the plume and PSI code | US EPA and NEA documents |
| P13 | Haze episode labels | DERIVED | episode detector tuning and test | labelled by the author from NEA advisories and news reports |
| P14 | Revision labels (feed value later changed in the archive) | DERIVED | fault-detector tuning and test | difference between P03 and P01 |
| P15 | Hourly dispersion meteorology and stability classes | DERIVED | dispersion screening | P05 + P06 via Turner's method |
| P16 | EDGAR grid sums for the Singapore domain | DERIVED | inventory | P08 + P07 |
| P17 | Hypothetical source: stack geometry and fuel input | ASSUMPTION | dispersion screening and inventory example | author's assumptions |
| P18 | Hypothetical source location | ILLUSTRATIVE | dispersion screening | arbitrary point on Jurong Island |
| P19 | Screening conventions: NO2 = NOx, SCREEN3 mixing-height rule, urban dispersion coefficients, assumed capacity factor | ASSUMPTION | dispersion screening and inventory | US EPA screening practice and author's choices |
| P20 | QA rule thresholds | ASSUMPTION | rule flags | author's a-priori limits (documented in docs/qa_flags.md) |
| P21 | Injected faults | SYNTHETIC | detector evaluation | seeded random generator |
| P22 | Hand-written test fixtures | SYNTHETIC | tests | author |

## Limitations

- **Labels.** The haze dates are the author's reading of advisories and news (some secondary reposts); revision labels treat every later change as an error, which over-counts faults; GECCO's events are mostly simulated by its organisers.
- **Few episodes.** 7 haze episodes, 3 of them held out, cannot give tight recall estimates; alarms outside the labelled windows include real but undocumented hazy days.
- **Development choices.** Settings were chosen on training data only, but the work was not strictly single-shot: the episode CUSUM was redesigned once after its first run missed most training episodes, and the supervised model and the rule-plus-robust union were added after the first held-out scores of the other air detectors had been seen. The ten-seed repeats and the intervals for the F1 gain were also added later, as a check on the ranking; no setting was changed because of them.
- **Synthetic faults are idealised.** Their shapes and sizes are the author's choices; real faults are messier.
- **Regional data only.** The archive gives one value per region, not per station, so station faults are only visible through regional aggregates.
- **Dispersion is screening.** Flat terrain, no building downwash, no chemistry (all NOx treated as NO2), mixing height from SCREEN3's wind-speed rule, cloud cover from Changi Airport about 37 km away, and a hypothetical source. It is not AERMOD and not a compliance result.
- **Inventory.** EDGAR is a global model inventory; the published comparison is for one pollutant, one year and from a secondary reproduction; land fractions assume uniform emissions within each 0.1-degree cell.
- **Snapshot.** Data were downloaded once in November 2026; the feed and archive can be revised again.

## How to run

Python 3.11. From the repository root:

```bash
python -m venv .venv                      # or: uv venv --python 3.11 .venv
source .venv/Scripts/activate             # Git Bash; PowerShell: .venv\Scripts\Activate.ps1; Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_data.py all          # downloads into ~/.cache/sg-env-monitoring-qa (set SGENV_CACHE to move it)
python run_all.py                         # every pipeline, then README.md
python -m pytest                          # offline tests on committed fixtures and results
python scripts/mutation_test.py           # plants bugs one at a time and re-runs the tests
```

## Tests and mutation testing

132 tests run offline on small committed fixtures; expected values in the core tests were worked out by hand or taken from the published examples, not copied from this code's output. The suite was mutation-tested: 64 bugs were planted one at a time in the core logic and the suite (without the README and snapshot tests) was re-run for each; 64 were caught and 0 are equivalent mutants that cannot change any result (score 100%, [`results/mutation_report.json`](results/mutation_report.json)).

## Repository layout

```
src/envqa/      fetch, air (two channels), qaflags, detectors, evaluate, audit, airqa, psi,
                met, isd, solar, stability, dispersion, verification, inventory, water, report
scripts/        fetch_data, run_air_qa, run_met, run_source_direction, run_dispersion,
                run_inventory, run_water_qa, run_checks, render_readme, mutation_test
data/           labelled events, inputs with provenance labels, inventory table, derived aggregates
results/        every number in this README (JSON/CSV), figures, audit logs of every flag
docs/           README template, data dictionary, QA flag definitions, methods note, sources
tests/          pytest suite; fixtures/ holds small inputs for offline runs
```

## Data sources and licences

Code: MIT licence, see [LICENSE](LICENSE). Data: NEA and URA data via data.gov.sg under the Singapore Open Data Licence; EDGAR (EU JRC) and GECCO 2018 (Zenodo) under CC BY 4.0; NOAA ISD and US EPA documents are US government works (but NOAA's ISD readme says that non-US data, which includes Changi Airport, cannot be redistributed, so only stability classes and summary statistics made from it are kept here). Full list with links, versions and access dates: [docs/sources.md](docs/sources.md).
