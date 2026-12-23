# sg-env-monitoring-qa

Quality assurance of Singapore's public air-quality and weather data, a structured emissions inventory, Gaussian plume screening for a hypothetical stack, and event detection on a public drinking-water data set.

> **Read this first.** This is a personal portfolio project on public data, built with AI assistance: an AI assistant drafted much of the code and text. The checks behind it are the tests, the verification against published examples and the mutation testing described below. It uses data that NEA and other agencies publish, but it is not affiliated with or endorsed by NEA, PUB or any other agency, and it is not an official analysis. The haze-episode labels were made by the author from public records. The dispersion part is a screening calculation for a hypothetical source that does not exist; it is not AERMOD and not a compliance assessment. Every number in this README is written by `scripts/render_readme.py` from the files in [`results/`](results/); a test fails if any number here cannot be found there.

<!-- README.md is generated from docs/README.template.md. Do not edit README.md by hand. -->

## What it does

- **Air monitoring QA.** Hourly regional PM2.5 from NEA's archive ({{archive_first}} to {{archive_last}}) and from the real-time feed, plus the full PSI table. Documented rule flags (range, rate of change, flat line, inter-region consistency, copied series, gaps, timestamp problems, internal consistency of the PSI table), a robust-statistics detector and two machine-learning detectors, all compared with the rule baseline on labels built from public records. Every flag goes to an audit log.
- **Water quality QA.** The same kind of flags and detectors on the GECCO 2018 drinking-water data, scored on its event labels.
- **Emissions inventory.** EDGAR national and gridded emissions for Singapore, a cross-check against a published national SO2 inventory, and an emission-factor estimate for the hypothetical source; every row carries a source, year, method and provenance label.
- **Dispersion screening.** A Gaussian plume model with Pasquill-Gifford stability classes and Briggs plume rise, verified against the published SCREEN3 and Turner worked examples, run with a year of real Singapore weather over a GIS receptor grid, with a sensitivity analysis.
- **Documentation.** A [data dictionary](docs/data_dictionary.md), the [QA flag definitions](docs/qa_flags.md) and a [methods note](docs/methods.md).

## Headline results

- **The official archive has repairable timestamp errors.** {{ts_unparseable}} unparseable timestamp and {{ts_duplicate_rows}} rows sharing duplicated timestamps (among them a 12-hour clock slip and a date that did not roll over at midnight); all {{ts_repaired}} misplaced rows were repaired from their neighbours, and the real-time feed confirms {{ts_confirmed}} of the repairs (it has no reading for the other {{ts_feed_missing}}).
- **The real-time feed is revised later.** Of {{comparable_cells}} region-hours in both channels, {{identical_share}} are identical; {{revised_10}} readings were later changed by at least {{revision_threshold}} ug/m3, the largest from {{largest_revision_feed}} to {{largest_revision_archive}} ug/m3 ({{largest_revision_region}}, {{largest_revision_at}}). The feed also misses {{feed_missing_share}} of hours.
- **Most revisions cannot be predicted from the live data.** On the held-out years no detector is reliably better than the rule baseline (F1 {{fd_rule_f1}}): the highest, the {{fd_best_method}}, reaches {{fd_best_f1}}, a gain of {{fd_best_gain}} with a {{ci_level}} interval of {{fd_best_gain_lo}} to {{fd_best_gain_hi}}. The robust detector lost most of its skill outside the training years (F1 {{fd_robust_train_f1}} in training, {{fd_robust_test_f1}} held out). On injected synthetic faults the methods work and complement each other: rule flags plus the robust detector catch at least {{syn_union_min_recall}} of every fault type.
- **A simple band rule catches every labelled haze episode.** NEA's own 1-hour PM2.5 band (Band II, in at least three regions; nothing tuned) caught {{ep_rule_all_detected}} of {{n_events}}, first alarm between {{ep_rule_all_min}} and {{ep_rule_all_max}} h from the documented start (negative = earlier). Alarms outside the labelled episodes ran at {{ep_rule_train_fa}} per year in the training years and {{ep_rule_test_fa}} in the held-out years. The tuned CUSUM caught {{ep_cusum_test_detected}} of the {{ep_rule_test_events}} held-out episodes.
- **The archive reproduces NEA's published annual means** within {{annual_max_abs}} ug/m3 in each of {{annual_years}} full years ({{annual_first}} to {{annual_last}}).
- **The plume code reproduces the published examples.** {{ver_passed}} of {{ver_checks}} checks pass: {{ver_screen3}} against SCREEN3's printed output, {{ver_turner}} against Turner's workbook and one against NEA's PSI example; SCREEN3's printed values are matched within {{ver_screen3_max}}.
- **Water quality.** On the held-out part of GECCO 2018 the rule baseline scores an official F1 of {{w_rule_f1}} and catches {{w_rule_events}} events with {{w_rule_fa}} false alarm episodes per day. The isolation forest is not reliably better: over {{w_seeds}} random seeds its F1 runs from {{w_seed_f1_min}} to {{w_seed_f1_max}} (median {{w_seed_f1_median}}).
- **Inventory.** EDGAR puts Singapore's 2022 SO2 at {{inv_so2_2022}}; for 2007, its land-based sources add up to {{inv_2007_land_ratio}} times those of the published national inventory, and the split between refineries and power stations differs a lot. In-domain shipping SO2 fell by {{inv_ship_change}} between the 2019 and 2022 grids.
- **Dispersion.** For the hypothetical {{d_q}} g/s NOx stack, the highest 1-hour concentration on land in a year of hourly weather is {{d_max1h}} ug/m3 ({{d_share_1h}} of the 1-hour NO2 target if all NOx were NO2), close to the SCREEN-style worst case of {{d_screen}} ug/m3.

## Air monitoring data QA

### Data

Two public channels carry the same NEA measurements: the **archive** (data.gov.sg "Historical 1-hr PM2.5" and "Historical 24-hr PSI", one CSV each) and the **real-time feed** (data.gov.sg v1 API, one document per day). The feed's day query never returns the 00:00 reading, so it is fetched separately ({{stale_midnight}} of those calls returned an older reading instead). Raw files stay in a cache outside git; daily aggregates are committed in [`data/derived/`](data/derived/).

### Timestamp problems in the archive

[`results/air/timestamp_repairs.csv`](results/air/timestamp_repairs.csv) lists each repair: a malformed ISO-style stamp, a noon reading stamped 00:00, a midnight reading that kept the previous day's date, and a duplicated hour. A row is repaired only when its neighbours leave exactly one free slot. The {{archive_rows}} rows then form a gap-free hourly series.

### Real-time feed against the archive

| | |
|---|---|
| Region-hours present in both | {{comparable_cells}} |
| Identical | {{identical_share}} |
| Changed later by at least {{thr_lo}} / {{revision_threshold}} / {{thr_hi}} ug/m3 | {{revised_5}} / {{revised_10}} / {{revised_20}} |
| Hours missing from the feed (from March 2016) | {{feed_missing_hours}} of {{feed_expected_hours}} |
| Publication delay, median / 99th percentile | {{latency_median}} / {{latency_p99}} min |
| Readings published more than two hours / one day late | {{late_2h}} / {{late_1d}} |
| 24-h PSI, archive vs feed: identical | {{psi_identical_share}} of {{psi_cells}} ({{psi_differ_gt5}} differ by more than five points) |

A reading that NEA later changed by at least {{revision_threshold}} ug/m3 is used as a label for "unreliable in real time" (threshold fixed before the first run; sensitivity below). This is the only public record of which live readings were wrong, and it is imperfect: a revision may also come from re-processing rather than a fault.

![Largest revision](results/figures/air_largest_revision.png)

### Rule flags

Thresholds were set before looking at any results: rate of change above {{rule_rate}} ug/m3 in an hour, the same value for {{rule_flat}} hours, a region more than max({{rule_dev_abs}} ug/m3, {{rule_dev_rel}} x) away from the median of the other regions, and a region identical to another for {{rule_copy}} hours. Counts per channel are in [`results/air/rule_flag_counts.csv`](results/air/rule_flag_counts.csv). The archive contains {{copy_runs}} runs ({{copy_hours}} region-hours) in which one region exactly repeats another for a day or more, which looks like substituted data rather than measurements.

### Detectors against the revisions

Everything from {{split_date}} on is held out: no setting was chosen on it (what was added after its scores were seen is listed under [Limitations](#limitations)); the years before it are for fitting and tuning. The robust detector flags |z| > {{robust_k}} on the difference from the median of the other regions (median/MAD z-score on a trailing {{robust_window_days}}-day window) plus a CUSUM for persistent offsets; the isolation forest flags scores above the {{iforest_q}}th percentile of its training scores; the gradient-boosting model is trained on the revision labels of the first two years and its threshold chosen on the third.

{{table:fault_test}}

What the numbers say:

- No method is shown to beat the rule baseline. A paired bootstrap over the {{fd_blocks}} held-out months gives a {{ci_level}} interval that includes zero for every method's F1 gain over the rule baseline ([`results/air/f1_gain_over_rule.csv`](results/air/f1_gain_over_rule.csv)). The table shows the isolation forest with random seed zero; over {{fd_seeds}} seeds its F1 runs from {{fd_seed_f1_min}} to {{fd_seed_f1_max}} ([`results/air/iforest_seeds.csv`](results/air/iforest_seeds.csv)).
- All methods are weak here. A revision is visible in real time only when the value is odd compared with the other regions or its own recent past; most revisions are small corrections of ordinary-looking values.
- The supervised model overfits: on the held-out years it raises {{fd_gbm_flags_test}} flags per thousand readings (against {{fd_gbm_flags_train}} in training) at {{fd_gbm_test_precision}} precision.
- The result depends on the label threshold, so all three are reported:

{{table:fault_sens}}

### Synthetic faults (injected, clearly synthetic)

{{syn_n}} faults of each type were injected at random into the archive's held-out years, away from the labelled haze episodes (spike, stuck value, offset, slow drift, copy of another region, drop to zero). Each cell is faults found / faults injected (median hours from fault start to first flag):

{{table:synthetic}}

Rules catch stuck and copied values that the statistical detectors cannot see; the robust detector catches offsets and drifts much sooner. Running both is the practical answer.

### Haze episodes

Episodes were labelled by the author from NEA haze advisories and news reports ([`data/events_air.csv`](data/events_air.csv) gives the dates, evidence and links). An alarm up to {{event_pre_h}} h before the documented start counts as early detection (negative delay). The CUSUM (k = {{episode_k}}, h = {{episode_h}} on the log ratio to a trailing {{episode_window_days}}-day median) was tuned on the training episodes only.

{{table:episodes}}

{{table:episode_events}}

The band rule finds every episode, and earlier than the CUSUM. The CUSUM raises fewer false alarms ({{ep_cusum_test_fa}} against {{ep_rule_test_fa}} per year held out, {{ep_cusum_train_fa}} against {{ep_rule_train_fa}} in training) but misses slow-onset haze: when PM2.5 has been creeping up for weeks, its trailing baseline rises with it.

![September 2019 haze](results/figures/air_haze_2019.png)

### Do the fault flags reject real haze data?

During the held-out haze episodes the rule baseline flags {{haze_rule_in}} of readings (outside haze: {{haze_rule_out}}), the robust detector {{haze_rob_in}} (outside: {{haze_rob_out}}) and the supervised model {{haze_gbm_in}}, while only {{haze_rev_in}} of those readings were later revised. Uneven haze across regions looks like a sensor fault to a spatial detector, so its flags during an episode need a person to review them before any data are removed.

### Internal consistency of the PSI table

Each published sub-index implies a concentration interval; it should overlap the published concentration once both roundings are allowed for.

{{table:psi}}

- From {{co_change_month}} the feed's 8-hour CO values are whole numbers ({{co_whole_after}} of them), so they no longer match the sub-index; the per-row check is suspended from that month and the change is logged once.
- The "national" PSI was below the largest national sub-index in {{psi_nat_bad}} hours between {{psi_nat_first}} and {{psi_nat_last}} (median gap {{psi_nat_median}} points). All regional rows are consistent.
- NEA's annual NO2 table on data.gov.sg contains every year twice ({{no2_dup_rows}} duplicate rows out of {{no2_rows}}).

### Validation against NEA's annual statistics

The mean of the five regional annual means matches NEA's published annual PM2.5 mean within {{annual_max_abs}} ug/m3 in every full year from {{annual_first}} to {{annual_last}} ([`results/air/annual_mean_validation.csv`](results/air/annual_mean_validation.csv)); NEA publishes whole numbers, so this is agreement within rounding.

### Wind direction during haze

Using the matching weather data, hours with a regional-median PM2.5 above {{cpf_threshold}} ug/m3 came mostly with winds from the east and south-east: E and SE together carried {{cpf19_e_se}} of such hours in September 2019 ({{cpf_high_2019}} hours) and SE alone {{cpf23_se}} in the 2023 window ({{cpf_high_2023}} hours); {{cpf_w_nw}} high hours came from the west or north-west. This is a screening direction analysis, not source apportionment ([`results/met/haze_wind_cpf.csv`](results/met/haze_wind_cpf.csv)).

## Water quality: GECCO 2018

One-minute measurements from a German drinking-water supplier ({{w_rows}} rows, {{w_first}} to {{w_last}}): chlorine dioxide at two sensors, pH, redox potential, conductivity, turbidity, plus temperature and two flows. The organisers marked {{w_events}} events; their rules say most events were simulated and imputed into the real series, so the labels test detection of realistic patterns, not of real incidents.

QA findings: the clock is local time and jumps back an hour at {{w_jump_at}} (end of daylight saving), producing {{w_dup_times}} rows with repeated local times; the pipeline rebuilds a strictly increasing clock and logs it. {{w_missing_rows}} rows have no measurements. Conductivity is reported in whole uS/cm and can sit on one value for hours, so the flat-line rule flags {{w_flat_leit}} conductivity minutes; these are review items, not proven faults.

Detectors were tuned on the development period ({{w_events_dev}} events, before {{w_split}}) and scored on the rest ({{w_events_test}} events, {{w_event_minutes_test}} event minutes):

{{table:water}}

The table shows the isolation forest with random seed zero, and its result depends on the seed. Of {{w_seeds}} seeds, {{w_seeds_all}} catch every held-out event at {{w_seeds_all_fa_min}} to {{w_seeds_all_fa_max}} false alarm episodes per day; the other {{w_seeds_rest}} catch {{w_seeds_rest_ev_min}} or {{w_seeds_rest_ev_max}} events and score F1 {{w_seeds_rest_f1_min}} to {{w_seeds_rest_f1_max}}, below the rule baseline ([`results/water/iforest_seeds.csv`](results/water/iforest_seeds.csv)). The development F1 does not tell the two groups apart ({{w_seed_dev_min}} to {{w_seed_dev_max}} for all seeds), so the forest cannot be called better than the rules; even for seed zero the {{ci_level}} interval of the F1 gain is {{w_gain_lo}} to {{w_gain_hi}}. The robust z-score overfits the development events (F1 {{w_rob_dev_f1}} there, {{w_rob_test_f1}} held out).

![Water events](results/figures/water_events_example.png)

## Emissions inventory

[`data/inventory/singapore_inventory.csv`](data/inventory/singapore_inventory.csv) has {{inv_rows}} rows ({{inv_rows_real}} REAL, {{inv_rows_derived}} DERIVED, {{inv_rows_assumption}} ASSUMPTION), each with pollutant, sector, year, value, unit, spatial scope, method, source, link, access date and a note.

- **National totals (EDGAR, 2022):** SO2 {{inv_so2_2022}}, NOx {{inv_nox_2022}}, PM2.5 {{inv_pm25_2022}}, NMVOC {{inv_nmvoc_2022}}, CO {{inv_co_2022}}. Largest SO2 sectors: {{inv_so2_top3}}. These totals exclude international shipping and aviation.
- **Cross-check with a published inventory.** NEA's 2007 SO2 inventory (read from a third-party reproduction; the original page was not found) gives {{inv_2007_pub}}; EDGAR's 2007 total is {{inv_2007_edgar}}. The match of totals hides a different split:

{{table:so2_2007}}

  EDGAR's national total for 2007 contains no shipping (international shipping is booked separately), so the fair comparison is land-based sources: EDGAR is {{inv_2007_land_ratio}} times the published {{inv_2007_land_pub}}.
- **Gridded view.** Summing EDGAR's {{inv_cells}} 0.1-degree cells around Singapore gives {{inv_domain_so2}} of SO2 in 2022, {{inv_domain_ratio}} times the national total, because the box includes shipping lanes and parts of Johor and the Riau Islands; shipping is {{inv_domain_ship_share}} of it. Weighting cells by their land share inside Singapore's boundary gives {{inv_land_so2}}. In-domain shipping SO2 fell from {{inv_ship_2019}} (2019) to {{inv_ship_2022}} (2022), in line with the IMO's global limit on sulphur in marine fuel, which took effect between the two years.
- **Emission-factor estimate.** The hypothetical gas turbine (AP-42 lean-premix factor, assumed fuel input and operating hours) emits {{inv_hyp_nox}} t of NOx a year, {{inv_hyp_share}} of EDGAR's national NOx.

![EDGAR SO2 grid](results/figures/inventory_so2_grid_2022.png)

## Dispersion screening (hypothetical stack, not AERMOD)

### Meteorology

Hourly wind and temperature come from the Banyan Road station on Jurong Island ({{met_primary_hours}} hours), with nearby stations filling gaps in the order of their correlation; {{met_usable}} of hours are usable. Stability classes follow Turner's method with Changi Airport cloud cover and ceiling (NOAA ISD) and the sun's elevation: {{met_stab}}. Light winds (mean {{met_mean_ws}} m/s; {{met_calm}} of hours below {{calm_threshold}} m/s) make E and F common ({{met_ef}}).

Met QA findings: the Upper Changi Road North wind sensor reported in only {{s24_wind_2024}} of hours in the dispersion year (its thermometer {{s24_temp_2024}}); where it did report (in the earlier year) its wind matched the Changi Airport observations (r = {{met19_corr}} over {{met19_hours}} hours, means {{met19_mean_s24}} and {{met19_mean_metar}} m/s). NCEI's ceiling field agrees with the ceiling rebuilt from the reported cloud layers in only {{met_ceiling_agree}} of hours; using it would change {{met_ceiling_changed}} of stability classes.

### Verification

[`results/dispersion/verification.csv`](results/dispersion/verification.csv): {{ver_screen3}} values printed in the SCREEN3 user's guide (buoyancy and momentum flux, stable and unstable plume rise, wind profile, stack-tip downwash, dispersion coefficients with buoyancy-induced dispersion, mixing heights and concentrations with lid reflections) and {{ver_turner}} values from Turner's workbook. SCREEN3's values, printed to about four significant figures, are matched within {{ver_screen3_max}}; the answers to Turner's {{ver_turner_problems}} concentration problems, given to two significant figures, match at that precision; sigmas read from his graphs agree with the ISC3 curve fits within {{ver_graph_max}}. Unit tests repeat the key cases with hand-worked numbers.

### Results

{{d_receptors}} receptors on a {{d_step}} m grid within {{d_half}} km of the stack ({{d_land_receptors}} on land, from the URA boundary), {{d_hours}} hours, urban dispersion coefficients:

| | |
|---|---|
| Highest 1-hour NOx on land | {{d_max1h}} ug/m3, {{d_max1h_dist}} km from the stack at {{d_max1h_bearing}} degrees; that hour had stability class {{d_max1h_stab}} and a wind of {{d_max1h_wind}} m/s ({{d_max1h_hour}}) |
| Highest 99.9th-percentile 1-hour value on land | {{d_p999}} ug/m3 |
| Highest annual mean on land | {{d_annual}} ug/m3, {{d_annual_dist}} km from the stack |
| Share of the NO2 targets (if NOx = NO2) | 1-hour: {{d_share_1h}}; annual: {{d_share_annual}} |
| SCREEN-style worst case (fixed stability and wind combinations) | {{d_screen}} ug/m3 (class {{d_screen_stab}}, {{d_screen_u}} m/s, {{d_screen_x}} km) |

The urban option models class F as E (as SCREEN3 does) and winds below {{wind_floor}} m/s as {{wind_floor}} m/s, so the highest values come from calm nights in every direction: the map of the yearly maximum is a ring a few kilometres out.

![Maximum 1-hour](results/figures/dispersion_max1h_2024.png)

### Sensitivity

One-at-a-time changes on a coarser grid (base case: {{sens_base_1h}} ug/m3 highest 1-hour, {{sens_base_annual}} ug/m3 highest annual mean). The largest effect on the 1-hour peak: {{sens_top_case}} ({{sens_top_change}}). Rural coefficients barely move the peak but change the annual mean by {{sens_rural_annual}}.

{{table:sensitivity}}

Some cases show no change for a reason: the 1-hour peak occurs at night in stable air, where the mixing lid does not apply and the urban option already merges class F into E; the exit velocity is always well above the stack-height wind, so stack-tip downwash never applies.

## Provenance

Every input carries a label ({{prov_inputs}} inputs: {{prov_real}} REAL, {{prov_derived}} DERIVED, {{prov_assumption}} ASSUMPTION, {{prov_illustrative}} ILLUSTRATIVE, {{prov_synthetic}} SYNTHETIC). REAL = taken from a public source; DERIVED = computed from REAL inputs by this project; ASSUMPTION = chosen by the author; ILLUSTRATIVE = a placeholder that shows how something works; SYNTHETIC = generated data.

{{table:provenance}}

## Limitations

- **Labels.** The haze dates are the author's reading of advisories and news (some secondary reposts); revision labels treat every later change as an error, which over-counts faults; GECCO's events are mostly simulated by its organisers.
- **Few episodes.** {{n_events}} haze episodes, {{n_events_test}} of them held out, cannot give tight recall estimates; alarms outside the labelled windows include real but undocumented hazy days.
- **Development choices.** Settings were chosen on training data only, but the work was not strictly single-shot: the episode CUSUM was redesigned once after its first run missed most training episodes, and the supervised model and the rule-plus-robust union were added after the first held-out scores of the other air detectors had been seen. The ten-seed repeats and the intervals for the F1 gain were also added later, as a check on the ranking; no setting was changed because of them.
- **Synthetic faults are idealised.** Their shapes and sizes are the author's choices; real faults are messier.
- **Regional data only.** The archive gives one value per region, not per station, so station faults are only visible through regional aggregates.
- **Dispersion is screening.** Flat terrain, no building downwash, no chemistry (all NOx treated as NO2), mixing height from SCREEN3's wind-speed rule, cloud cover from Changi Airport about {{changi_km}} km away, and a hypothetical source. It is not AERMOD and not a compliance result.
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

{{tests}} tests run offline on small committed fixtures; expected values in the core tests were worked out by hand or taken from the published examples, not copied from this code's output. The suite was mutation-tested: {{mut_total}} bugs were planted one at a time in the core logic and the suite (without the README and snapshot tests) was re-run for each; {{mut_killed}} were caught and {{mut_equivalent}} are equivalent mutants that cannot change any result (score {{mut_score}}, [`results/mutation_report.json`](results/mutation_report.json)).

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
