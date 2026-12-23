# Sources, licences and access dates

All data were downloaded on 18 November 2026 (Singapore time; 17 November UTC). File sizes and SHA-256 hashes of
every downloaded file are in [`data/manifest/`](../data/manifest/) (copied from the cache manifests).

## Data

| Source | What was used | Licence / terms | Link |
|---|---|---|---|
| NEA via data.gov.sg: Historical 1-hr PM2.5 (dataset `d_6c0d5fc34838b12472475fdb73c0af29`, updated 20 Oct 2026) | regional hourly PM2.5, Apr 2014 - Sep 2026 | Singapore Open Data Licence v1.0 | https://data.gov.sg/datasets/d_6c0d5fc34838b12472475fdb73c0af29/view |
| NEA via data.gov.sg: Historical 24-hr PSI (`d_b4cf557f8750260d229c49fd768e11ed`) | regional 24-h PSI | Singapore Open Data Licence v1.0 | https://data.gov.sg/datasets/d_b4cf557f8750260d229c49fd768e11ed/view |
| NEA via data.gov.sg v1 real-time API: `pm25`, `psi`, `air-temperature`, `relative-humidity`, `wind-speed`, `wind-direction`, `rainfall` | real-time air quality Feb 2016 - Sep 2026; 1-minute weather for 2019, Sep-Oct 2023 and 2024 | Singapore Open Data Licence v1.0 | https://api.data.gov.sg/v1/environment/ |
| NEA via data.gov.sg: annual air pollutant statistics (collections 1365-1370) | PM2.5, NO2, SO2, PM10, O3, CO annual statistics | Singapore Open Data Licence v1.0 | https://data.gov.sg/collections/1369/view |
| URA via data.gov.sg: Master Plan 2019 Region Boundary (No Sea) (`d_bf4d24df9129d5a8ff8cf82e20959ee0`) | land outline for maps, receptor land mask, inventory land fractions | Singapore Open Data Licence v1.0 | https://data.gov.sg/datasets/d_bf4d24df9129d5a8ff8cf82e20959ee0/view |
| NOAA NCEI Integrated Surface Database, station 486980-99999 (Singapore Changi Airport) | 2014-2025 files; cloud layers, ceiling, wind | US government service; its readme (https://www.ncei.noaa.gov/pub/data/noaa/readme.txt) says the non-US data in ISD fall under WMO Resolution 40 and "cannot be redistributed to other users or customers". Changi Airport is non-US data, so no hourly observation from it is committed, only stability classes and summary statistics. | https://www.ncei.noaa.gov/pub/data/noaa/ |
| EC-JRC, EDGAR v8.1 air pollutants, release of August 2024 | country/sector tables 1970-2022 for nine pollutants; 2022 grids for SO2, NOx, PM2.5 by sector; 2019 SO2 grids (total and shipping) | CC BY 4.0 ("Users of the data are obliged to acknowledge the source of the data with a reference to the EDGARv8.1 air pollutant website") | https://edgar.jrc.ec.europa.eu/dataset_ap81 |
| GECCO Industrial Challenge 2018 dataset (Moritz, Rehbach, Chandrasekaran, Rebolledo, Bartz-Beielstein; data from Thueringer Fernwasserversorgung) | `1_gecco2018_water_quality.csv`; the rules PDF for the label description | CC BY 4.0 | https://doi.org/10.5281/zenodo.3884398 |

Changes made to CC BY 4.0 data: EDGAR values converted from kt to t, summed over grid cells and
weighted by land fractions; GECCO timestamps converted to a strictly increasing clock. Committed
derived files from data.gov.sg data are adaptations under the Singapore Open Data Licence
("Contains information from ... accessed on 18 November 2026 from data.gov.sg").

## Published figures and methods

| Document | Used for |
|---|---|
| US EPA, *User's Guide for the Industrial Source Complex (ISC3) Dispersion Models, Vol. II: Description of Model Algorithms*, EPA-454/B-95-003b (1995) | plume rise, wind profile, dispersion coefficients, vertical term (https://gaftp.epa.gov/Air/aqmg/SCRAM/models/other/isc3/isc3v2.pdf) |
| US EPA, *SCREEN3 Model User's Guide*, EPA-454/B-95-004 (1995) | verification examples (Figures 2 and 5), mixing-height rule, worst-case meteorology combinations (https://gaftp.epa.gov/Air/aqmg/SCRAM/models/screening/screen3/screen3d.pdf) |
| US EPA, *Meteorological Monitoring Guidance for Regulatory Modeling Applications*, EPA-454/R-99-005 (2000) | Turner's method, Tables 6-4 to 6-6 (https://www.epa.gov/sites/default/files/2020-10/documents/mmgrma_0.pdf) |
| D. B. Turner, *Workbook of Atmospheric Dispersion Estimates*, PHS Publication 999-AP-26, revised 1970 | worked problems 1-3 and Table 7-1 (scan: https://archive.org/details/in.ernet.dli.2015.165670) |
| US EPA, AP-42 Section 3.1 Stationary Gas Turbines (04/00), Tables 3.1-1 and 3.1-2a | emission factors (https://www.epa.gov/sites/default/files/2020-10/documents/c03s01.pdf) |
| NOAA GML, *General Solar Position Calculations* | solar elevation, sunrise and sunset equations |
| NOAA NCEI, *Federal Climate Complex Data Documentation for Integrated Surface Data* (isd-format-document.pdf) | ISD field positions and code tables (https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf) |
| NEA, *Computation of the Pollutant Standards Index (PSI)*, last updated March 2014 | PSI breakpoints and worked example (https://www.haze.gov.sg/docs/default-source/faq/computation-of-the-pollutant-standards-index-(psi).pdf) |
| NEA, Singapore Ambient Air Quality Targets (Annex I of the air quality page) | NO2 targets of 200 ug/m3 (1-hour) and 40 ug/m3 (annual) used for scale (https://www.nea.gov.sg/our-services/pollution-control/air-pollution/air-quality) |
| GECCO 2018 Industrial Challenge rules (Rehbach et al., 2018), in the Zenodo record | how the event labels were made; official F1 metric |
| NEA 2010 SO2 emission inventory (2007 data), as reproduced at https://wshsingapore.blogspot.com/2012/05/singapore-air-regulations-and-how-much.html | published sector figures for the cross-check (secondary source) |

## Haze episode records

The dates and links for each labelled episode are in [`data/events_air.csv`](../data/events_air.csv):
NEA haze situation updates (2019, 2023, 2026), news reports citing NEA readings (2014-2016, 2023,
2026), and the encyclopedia article on the 2015 Southeast Asian haze for that episode's end date.
