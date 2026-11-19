"""Which wind directions bring high PM2.5? Conditional probability function (CPF) by wind sector for
the labelled haze windows of 2019 and 2023, using the matching 1-minute station weather.

CPF(sector) = (hours from the sector with regional-median PM2.5 above the threshold) /
(all hours from the sector). Wind direction per hour = unit-vector mean over all stations with
data (network mean), so one local sensor does not dominate. Writes results/met/haze_wind_cpf.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from envqa import airqa, config, met, util  # noqa: E402

SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
THRESHOLD = 37.5  # ug/m3: Singapore's 24-h PM2.5 target value, used here only as a "high hour" cut-off
WINDOWS = {"H2019-09": ("2019-09-01", "2019-09-30"), "H2023-10": ("2023-09-01", "2023-10-31")}


def network_direction(start, end):
    w, _ = met.load_minutes("wind-direction", start, end)
    h, _ = met.hourly("wind-direction", w)
    r = np.radians(h)
    return (np.degrees(np.arctan2(np.sin(r).mean(axis=1), np.cos(r).mean(axis=1))) + 360) % 360, h.notna().sum(axis=1)


def main():
    archive, _, _ = airqa.load_archive()
    med = airqa.episode_series(archive)
    rows = []
    for name, (a, b) in WINDOWS.items():
        wd, n_st = network_direction(a, b)
        df = pd.DataFrame({"wd": wd, "n_stations": n_st, "pm": med.reindex(wd.index)}).dropna()
        df = df[df["n_stations"] >= 5]
        df["sector"] = [SECTORS[int(((x + 22.5) % 360) // 45)] for x in df["wd"]]
        high = df["pm"] > THRESHOLD
        for s in SECTORS:
            sel = df["sector"] == s
            rows.append({"window": name, "sector": s, "hours": int(sel.sum()), "high_hours": int((sel & high).sum()),
                         "cpf": float((sel & high).sum() / sel.sum()) if sel.sum() else float("nan"),
                         "share_of_high_hours": float((sel & high).sum() / high.sum()) if high.sum() else float("nan")})
    out = pd.DataFrame(rows)
    util.write_csv(out, config.RESULTS / "met" / "haze_wind_cpf.csv", float_format="%.4f")
    o = out.set_index(["window", "sector"])
    util.write_json({
        "threshold_ugm3": THRESHOLD,
        "share_high_hours_E_SE_2019": float(o.loc[("H2019-09", "E"), "share_of_high_hours"]
                                            + o.loc[("H2019-09", "SE"), "share_of_high_hours"]),
        "share_high_hours_SE_2023": float(o.loc[("H2023-10", "SE"), "share_of_high_hours"]),
        "high_hours_from_W_NW_both_windows": int(out[out["sector"].isin(["W", "NW"])]["high_hours"].sum()),
        "high_hours_2019": int(out[out["window"] == "H2019-09"]["high_hours"].sum()),
        "high_hours_2023": int(out[out["window"] == "H2023-10"]["high_hours"].sum()),
    }, config.RESULTS / "met" / "haze_wind_summary.json")
    print(out.to_string())


if __name__ == "__main__":
    main()
