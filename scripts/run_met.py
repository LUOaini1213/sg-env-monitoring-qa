"""Meteorology for the dispersion screening year: hourly station data, QA, Changi cloud and ceiling,
Turner stability classes. Writes data/derived/met_hourly_<year>.csv and results/met/*.

Needs `python scripts/fetch_data.py met isd`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from envqa import audit, config, isd, met, solar, stability, util  # noqa: E402

PRIMARY = "S117"          # Banyan Road, Jurong Island: the station nearest the hypothetical source
CANDIDATES = ("S115", "S116", "S44")  # substitutes, ranked by hourly wind-speed correlation with S117
ISD_COLUMNS = ["cover_tenths", "ceiling_ft", "ceiling_ft_isd_field"]
CHANGI = "S24"            # Upper Changi Road North, compared with the Changi Airport METAR
CHANGI_LATLON = (1.3678, 103.9826)
SOURCE_LATLON = (1.2640, 103.6700)   # hypothetical source (see scripts/run_dispersion.py)


def haversine_km(a, b) -> float:
    """Great-circle distance between two (lat, lon) points in km (Changi Airport: 1.3502 N, 103.9940 E)."""
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def main(year: int = config.DISPERSION_YEAR):
    out = config.RESULTS / "met"
    out.mkdir(parents=True, exist_ok=True)
    start, end = f"{year}-01-01", f"{year}-12-31"
    log = audit.AuditLog()
    hourly, counts, stations = {}, {}, None
    for ep in met.ENDPOINTS:
        w, md = met.load_minutes(ep, start, end)
        log.add(met.met_flags(ep, w, f"met_{ep}"), method="rule", stage="met")
        h, c = met.hourly(ep, w)
        idx = pd.date_range(f"{year}-01-01 01:00", f"{year + 1}-01-01 00:00", freq="h")
        hourly[ep] = h.reindex(idx)
        counts[ep] = c.reindex(idx).fillna(0)
        stations = md if stations is None else pd.concat([stations, md]).drop_duplicates("station_id")
    comp = pd.DataFrame({ep: hourly[ep].notna().mean() for ep in met.ENDPOINTS})
    comp.index.name = "station_id"
    comp = comp.reset_index().merge(stations, on="station_id", how="left")
    util.write_csv(comp, out / f"station_completeness_{year}.csv", float_format="%.4f")

    # ---- substitution order for the dispersion station, by correlation of hourly wind speed
    ws = hourly["wind-speed"]
    corr = {c: float(ws[PRIMARY].corr(ws[c])) for c in CANDIDATES if c in ws}
    order = [PRIMARY] + sorted(corr, key=corr.get, reverse=True)
    sel = pd.DataFrame(index=ws.index)
    sel["station_used"] = None
    for v, ep in (("wind_speed", "wind-speed"), ("wind_dir", "wind-direction"), ("temp_c", "air-temperature")):
        sel[v] = np.nan
    for st in order:
        need = sel["wind_speed"].isna() | sel["wind_dir"].isna() | sel["temp_c"].isna()
        have = need & hourly["wind-speed"].get(st, pd.Series(np.nan, index=ws.index)).notna() \
            & hourly["wind-direction"].get(st, pd.Series(np.nan, index=ws.index)).notna() \
            & hourly["air-temperature"].get(st, pd.Series(np.nan, index=ws.index)).notna()
        sel.loc[have, "wind_speed"] = hourly["wind-speed"][st][have]
        sel.loc[have, "wind_dir"] = hourly["wind-direction"][st][have]
        sel.loc[have, "temp_c"] = hourly["air-temperature"][st][have]
        sel.loc[have, "station_used"] = st

    # ---- Changi Airport METAR: cloud cover and ceiling; compare wind with the S24 station
    df = isd.read_isd(config.CACHE / "noaa_isd" / f"{config.CHANGI_ISD_ID}-{year}.gz")
    hm = isd.hourly_metar(df)
    hm = hm[~hm.index.duplicated()].reindex(sel.index)
    # nearest METAR within 60 minutes fills a missing top-of-hour report
    allm = df[df["report_type"] == "FM-15"].copy()
    allm.index = allm["time_utc"] + pd.Timedelta(hours=8)
    allm = allm[~allm.index.duplicated()].sort_index()
    allm["cover_tenths"] = allm["cover_code"].map(lambda c: isd.COVER_TENTHS.get(int(c), np.nan) if not np.isnan(c) else np.nan)
    near = allm[["cover_tenths", "ceiling_layers_m", "ceiling_m", "wind_speed"]].reindex(
        sel.index, method="nearest", tolerance=pd.Timedelta(minutes=60))
    sel["cover_tenths"] = hm["cover_tenths"].fillna(near["cover_tenths"])
    ceil_layers = hm["ceiling_layers_m"].fillna(near["ceiling_layers_m"])
    sel["ceiling_ft"] = ceil_layers / 0.3048
    sel["ceiling_ft_isd_field"] = hm["ceiling_m"].fillna(near["ceiling_m"]).replace(22000, np.inf) / 0.3048
    both = hm["ceiling_m"].notna() & hm["ceiling_layers_m"].notna()
    agree = np.isclose(hm.loc[both, "ceiling_m"].replace(22000, np.inf), hm.loc[both, "ceiling_layers_m"])

    # ---- solar altitude at mid-hour, day/night (Turner: night = 1 h before sunset to 1 h after sunrise)
    mid_local = sel.index - pd.Timedelta(minutes=30)
    mid_utc = mid_local - pd.Timedelta(hours=8)
    lat, lon = SOURCE_LATLON
    sel["solar_altitude_deg"] = solar.elevation_deg(mid_utc, lat, lon)
    # sunrise/sunset of the local calendar day (the function's date argument is the day whose UTC
    # times are returned; for Singapore the UTC sunrise falls on the previous UTC day, which the
    # negative minute offset already handles)
    r_utc, s_utc = solar.sunrise_sunset_utc(pd.DatetimeIndex(mid_local.normalize()), lat, lon)
    r_l = pd.DatetimeIndex(r_utc) + pd.Timedelta(hours=8)
    s_l = pd.DatetimeIndex(s_utc) + pd.Timedelta(hours=8)
    day = (mid_local >= r_l + pd.Timedelta(hours=1)) & (mid_local <= s_l - pd.Timedelta(hours=1))
    sel["night"] = ~np.asarray(day)
    sel["stability"] = stability.classify(sel["wind_speed"], sel["night"], sel["cover_tenths"],
                                          sel["ceiling_ft"].fillna(np.inf), sel["solar_altitude_deg"])
    sel["stability_isd_ceiling"] = stability.classify(sel["wind_speed"], sel["night"], sel["cover_tenths"],
                                                      sel["ceiling_ft_isd_field"].fillna(np.inf),
                                                      sel["solar_altitude_deg"])
    sel["rain_mm"] = hourly["rainfall"].get(PRIMARY, pd.Series(np.nan, index=sel.index))
    sel.index.name = "hour_ending"
    usable = sel[["wind_speed", "wind_dir", "temp_c", "stability"]].notna().all(axis=1)
    # NOAA's ISD readme says the non-US data may not be passed on, so the airport's hourly cloud cover
    # and ceiling stay out of the committed table; only the stability classes made from them are kept
    util.write_csv(sel.drop(columns=ISD_COLUMNS).reset_index(), config.DATA / "derived" / f"met_hourly_{year}.csv", float_format="%.3f")

    # ---- summaries
    letters = {i + 1: c for i, c in enumerate("ABCDEF")}
    freq = sel["stability"].map(letters).value_counts(normalize=True).reindex(list("ABCDEF")).fillna(0)
    sector = ((sel["wind_dir"] + 22.5) // 45 % 8).map(dict(enumerate(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])))
    joint = pd.crosstab(sel["stability"].map(letters), sector, normalize=True)
    util.write_csv(joint.reset_index().rename(columns={"stability": "class"}), out / f"stability_by_sector_{year}.csv",
                   float_format="%.4f")
    s24 = hourly["wind-speed"].get(CHANGI, pd.Series(np.nan, index=sel.index))
    isd_ws = hm["wind_speed"]
    okw = s24.notna() & isd_ws.notna()
    summary = {
        "year": year, "hours": int(len(sel)), "usable_hours": int(usable.sum()),
        "usable_share": float(usable.mean()),
        "station_order": order, "station_corr_wind_speed": corr,
        "hours_by_station": sel["station_used"].value_counts().to_dict(),
        "metar_hours_top_of_hour": int(hm["cover_tenths"].notna().sum()),
        "cover_filled_from_nearest_metar": int((hm["cover_tenths"].isna() & near["cover_tenths"].notna()).sum()),
        "ceiling_isd_vs_layers_agreement": float(np.mean(agree)) if len(agree) else None,
        "stability_frequency": freq.to_dict(),
        "stability_share_stable_EF": float(freq["E"] + freq["F"]),
        "stability_changed_by_isd_ceiling_field": float((sel["stability"] != sel["stability_isd_ceiling"])[usable].mean()),
        "mean_wind_speed_ms": float(sel["wind_speed"].mean()),
        "calm_threshold_ms": 1.0,
        "calm_share_below_1ms": float((sel["wind_speed"] < 1.0).mean()),
        "s24_vs_changi_metar_wind": {
            "hours": int(okw.sum()), "corr": float(s24[okw].corr(isd_ws[okw])),
            "mean_s24": float(s24[okw].mean()), "mean_metar": float(isd_ws[okw].mean()),
        },
        "night_share": float(sel["night"].mean()),
        "changi_distance_km": float(haversine_km(SOURCE_LATLON, (1.3502, 103.9940))),
    }
    util.write_json(summary, out / f"summary_{year}.json")
    log.write(config.RESULTS / "audit" / f"met_flag_log_{year}.csv.gz")
    util.write_json(log.summary(), config.RESULTS / "audit" / f"met_flag_log_{year}_summary.json")
    print(summary)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else config.DISPERSION_YEAR)
