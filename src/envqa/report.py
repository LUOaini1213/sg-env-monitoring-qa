"""Render README.md from docs/README.template.md and the files in results/.

Every number in the README is produced here from a results file. Placeholders are {{name}} for a
value and {{table:name}} for a markdown table. A test re-renders the README and fails if the
committed file differs, if a placeholder is unfilled, or if any number in the README cannot be
found in results/.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import config

TEMPLATE = config.DOCS / "README.template.md"
README = config.ROOT / "README.md"
R = config.RESULTS


def _j(rel: str) -> dict:
    return json.loads((R / rel).read_text(encoding="utf-8"))


def _c(rel: str) -> pd.DataFrame:
    return pd.read_csv(R / rel)


def n0(x) -> str:
    return f"{int(round(float(x))):,}"


def f1(x) -> str:
    return f"{float(x):.1f}"


def f2(x) -> str:
    return f"{float(x):.2f}"


def f3(x) -> str:
    return f"{float(x):.3f}"


def pct(x, d=1) -> str:
    return f"{100 * float(x):.{d}f}%"


def kt(x_t) -> str:
    return f"{float(x_t) / 1000:.1f} kt"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build() -> tuple[dict, dict]:
    v, t = {}, {}
    air = _j("air/summary.json")
    ch = air["channels"]
    v["archive_rows"] = n0(ch["archive_rows"])
    v["archive_first"] = ch["archive_first_hour"][:10]
    v["archive_last"] = ch["archive_last_day"]
    v["ts_unparseable"] = n0(ch["timestamp_flags"].get("TS_UNPARSEABLE", 0))
    v["ts_duplicate_rows"] = n0(ch["timestamp_flags"].get("TS_DUPLICATE", 0))
    v["ts_repaired"] = n0(ch["repairs"])
    v["ts_confirmed"] = n0(ch["repairs_confirmed_by_feed"])
    v["ts_feed_missing"] = n0(ch["repairs_feed_missing"])
    v["feed_missing_hours"] = n0(ch["feed_missing_hours_from_2016_03"])
    v["feed_expected_hours"] = n0(ch["feed_expected_hours_from_2016_03"])
    v["feed_missing_share"] = pct(ch["feed_missing_share"])
    v["comparable_cells"] = n0(ch["comparable_cells"])
    v["identical_share"] = pct(ch["identical_share"])
    v["revised_5"] = n0(ch["revised_cells_ge_5"])
    v["revised_10"] = n0(ch["revised_cells_ge_10"])
    v["revised_20"] = n0(ch["revised_cells_ge_20"])
    v["revision_threshold"] = n0(ch["revision_threshold"])
    v["largest_revision"] = n0(ch["largest_revision"])
    v["largest_revision_at"] = ch["largest_revision_at"][:16]
    v["largest_revision_region"] = ch["largest_revision_region"]
    v["largest_revision_feed"] = n0(ch["largest_revision_feed"])
    v["largest_revision_archive"] = n0(ch["largest_revision_archive"])
    v["latency_median"] = f1(ch["feed_latency_median_min"])
    v["latency_p99"] = f1(ch["feed_latency_p99_min"])
    v["late_2h"] = n0(ch["feed_published_over_2h_late"])
    v["late_1d"] = n0(ch["feed_published_over_1d_late"])
    v["stale_midnight"] = n0(ch["feed_stale_midnight_responses"])
    v["copy_runs"] = n0(ch["archive_copy_runs"])
    v["copy_hours"] = n0(ch["archive_copy_hours"])
    v["psi_identical_share"] = pct(ch["psi_archive_vs_feed_identical_share"])
    v["psi_cells"] = n0(ch["psi_archive_vs_feed_cells"])
    v["psi_differ_gt5"] = n0(ch["psi_archive_vs_feed_differ_gt5"])
    no2 = ch["annual_tables"]["annual_no2_mean"]
    v["no2_dup_rows"] = n0(no2["exact_duplicate_rows"])
    v["no2_rows"] = n0(no2["rows"])
    v["split_date"] = air["split_first_test_hour"][:10]
    v["event_pre_h"] = n0(air["event_pre_hours"])
    v["robust_window_days"] = n0(air["robust_window_days"])
    v["episode_window_days"] = n0(air["episode_window_days"])
    v["n_events"] = n0(air["labelled_episodes"])
    v["n_events_test"] = n0(air["labelled_episodes_test"])
    v["robust_k"] = f1(air["robust_params"]["k"])
    v["iforest_q"] = f1(100 * air["iforest_params"]["quantile"])
    v["episode_k"] = f1(air["episode_params"]["k"])
    v["episode_h"] = f1(air["episode_params"]["h"])
    v["rule_rate"] = n0(air["rules"]["RATE"]["max_step"])
    v["rule_flat"] = n0(air["rules"]["FLAT"]["min_run"])
    v["rule_dev_abs"] = n0(air["rules"]["REGION_DEV"]["abs_thr"])
    v["rule_dev_rel"] = f1(air["rules"]["REGION_DEV"]["rel_thr"])
    v["rule_copy"] = n0(air["rules"]["REGION_COPY"]["min_run"])

    fd = _c("air/fault_detection_revisions.csv")
    test = fd[fd["period"].str.startswith("test")].copy()
    best = test.loc[test["f1"].idxmax()]
    v["fd_best_method"] = best["method"]
    v["fd_best_f1"] = f3(best["f1"])
    v["fd_best_precision"] = pct(best["precision"])
    v["fd_best_recall"] = pct(best["recall"])
    gain = _c("air/f1_gain_over_rule.csv").set_index("method").loc[best["method"]]
    v["fd_best_gain"] = f3(gain["f1_gain"])
    v["fd_best_gain_lo"] = f3(gain["ci_low"])
    v["fd_best_gain_hi"] = f3(gain["ci_high"])
    v["fd_blocks"] = n0(gain["blocks"])
    v["ci_level"] = pct(gain["level"], 0)
    fs = _c("air/iforest_seeds.csv")
    v["fd_seeds"] = n0(len(fs))
    v["fd_seed_f1_min"] = f3(fs["f1_test"].min())
    v["fd_seed_f1_max"] = f3(fs["f1_test"].max())
    rule = test[test["method"] == "rule baseline"].iloc[0]
    v["fd_rule_f1"] = f3(rule["f1"])
    rob_tr = fd[(fd["method"] == "robust z + CUSUM") & fd["period"].str.startswith("train")].iloc[0]
    rob_te = test[test["method"] == "robust z + CUSUM"].iloc[0]
    v["fd_robust_train_f1"] = f3(rob_tr["f1"])
    v["fd_robust_test_f1"] = f3(rob_te["f1"])
    gbm_tr = fd[(fd["method"] == "gradient boosting (supervised)") & fd["period"].str.startswith("train")].iloc[0]
    gbm_te = test[test["method"] == "gradient boosting (supervised)"].iloc[0]
    v["fd_gbm_test_f1"] = f3(gbm_te["f1"])
    v["fd_gbm_test_precision"] = pct(gbm_te["precision"])
    v["fd_gbm_flags_test"] = f1(gbm_te["flags_per_1000_cells"])
    v["fd_gbm_flags_train"] = f1(gbm_tr["flags_per_1000_cells"])
    tt = test.copy()
    tt["Precision"] = tt["precision"].map(f3)
    tt["Recall"] = tt["recall"].map(f3)
    tt["F1"] = tt["f1"].map(f3)
    tt["Revision runs caught"] = [f"{int(a)} of {int(b)}" for a, b in zip(tt["runs_detected"], tt["revision_runs"])]
    tt["Flags per thousand readings"] = tt["flags_per_1000_cells"].map(f2)
    t["fault_test"] = md_table(tt[["method", "Precision", "Recall", "F1", "Revision runs caught",
                                   "Flags per thousand readings"]].rename(columns={"method": "Method"}))
    sens = _c("air/fault_detection_threshold_sensitivity.csv")
    v["thr_lo"] = n0(sens["threshold"].min())
    v["thr_hi"] = n0(sens["threshold"].max())
    sens["F1"] = sens["f1"].map(f3)
    piv = sens.pivot(index="method", columns="threshold", values="F1").reset_index()
    piv.columns = ["Method"] + [f"F1, revision >= {int(c)} ug/m3" for c in piv.columns[1:]]
    t["fault_sens"] = md_table(piv)

    syn = _c("air/synthetic_faults_by_type.csv")
    syn["cell"] = [f"{int(a)}/{int(b)}" + (f" ({d:.0f} h)" if pd.notna(d) else "") for a, b, d in
                   zip(syn["detected"], syn["n"], syn["median_delay"])]
    sp = syn.pivot(index="method", columns="type", values="cell").reset_index()
    order = ["rule baseline", "robust z + CUSUM", "rule + robust (union)", "isolation forest",
             "gradient boosting (supervised)"]
    sp["o"] = sp["method"].map({m: i for i, m in enumerate(order)})
    sp = sp.sort_values("o").drop(columns="o")
    sp.columns = ["Method"] + [c for c in sp.columns[1:]]
    t["synthetic"] = md_table(sp)
    v["syn_n"] = n0(syn["n"].iloc[0])
    union = syn[syn["method"] == "rule + robust (union)"]
    v["syn_union_min_recall"] = pct(union["recall"].min(), 1)

    es = _c("air/episode_summary.csv")
    es["Events detected"] = [f"{int(a)} of {int(b)}" for a, b in zip(es["detected"], es["events"])]
    es["False alarms per year"] = es["false_alarms_per_year"].map(f2)
    es["Median delay (h)"] = es["median_delay"].map(lambda x: f"{x:.0f}" if pd.notna(x) else "-")
    t["episodes"] = md_table(es[["method", "period", "Events detected", "False alarms per year",
                                 "Median delay (h)"]].rename(columns={"method": "Method", "period": "Period"}))
    ee = _c("air/episode_events.csv")
    rule_ev = ee[ee["method"].str.startswith("NEA")]
    cus_ev = ee[ee["method"] == "robust CUSUM"]
    rows = []
    for _, a in rule_ev.iterrows():
        b = cus_ev[cus_ev["event_id"] == a["event_id"]].iloc[0]
        rows.append({"Episode": a["event_id"], "Documented dates": f"{a['start_date']} to {a['end_date']}",
                     "Period": a["period"],
                     "Band rule delay (h)": f"{a['delay']:.0f}" if a["detected"] else "missed",
                     "CUSUM delay (h)": f"{b['delay']:.0f}" if b["detected"] else "missed"})
    t["episode_events"] = md_table(pd.DataFrame(rows))
    tst = es[(es["period"] == "test") & es["method"].str.startswith("NEA")].iloc[0]
    v["ep_rule_test_events"] = n0(tst["events"])
    v["ep_rule_all_detected"] = n0(rule_ev["detected"].sum())
    v["ep_rule_all_min"] = f"{rule_ev['delay'].min():.0f}"
    v["ep_rule_all_max"] = f"{rule_ev['delay'].max():+.0f}"
    fa_train = es[es["period"] == "train"].set_index("method")["false_alarms_per_year"]
    v["ep_rule_train_fa"] = f2(fa_train[tst["method"]])
    v["ep_cusum_train_fa"] = f2(fa_train["robust CUSUM"])
    v["ep_rule_test_fa"] = f2(tst["false_alarms_per_year"])
    cst = es[(es["period"] == "test") & (es["method"] == "robust CUSUM")].iloc[0]
    v["ep_cusum_test_detected"] = n0(cst["detected"])
    v["ep_cusum_test_fa"] = f2(cst["false_alarms_per_year"])
    v["ep_cusum_test_delay"] = f"{cst['median_delay']:.0f}"

    fh = _c("air/flags_during_haze.csv").set_index("method")
    v["haze_rule_in"] = pct(fh.loc["rule baseline", "flag_rate_in_haze"], 2)
    v["haze_rule_out"] = pct(fh.loc["rule baseline", "flag_rate_outside_haze"], 2)
    v["haze_rob_in"] = pct(fh.loc["robust z + CUSUM", "flag_rate_in_haze"], 2)
    v["haze_rob_out"] = pct(fh.loc["robust z + CUSUM", "flag_rate_outside_haze"], 2)
    v["haze_gbm_in"] = pct(fh.loc["gradient boosting (supervised)", "flag_rate_in_haze"], 2)
    v["haze_rev_in"] = pct(fh.loc["rule baseline", "revision_rate_in_haze"], 2)

    psi = _j("air/psi_consistency.json")
    pc = []
    for c in psi["checks"]:
        pc.append({"Check": c["check"], "Period": c["period"], "Readings": n0(c["n"]),
                   "Consistent": pct(c["consistent_share"]),
                   "Off by more than one step": n0(c["gap_over_1_step"]) if "gap_over_1_step" in c else "-"})
    t["psi"] = md_table(pd.DataFrame(pc))
    nat = [c for c in psi["checks"] if c["check"] == "PSI vs max sub-index" and c["period"] == "national"][0]
    v["psi_nat_bad"] = n0(nat["inconsistent"])
    v["psi_nat_first"] = (nat["first"] or "")[:10]
    v["psi_nat_last"] = (nat["last"] or "")[:10]
    v["psi_nat_median"] = n0(abs(nat["median_psi_minus_max_sub"]))
    co_change = [c for c in psi["precision_changes"] if c["metric"] == "co_eight_hour_max"][0]
    v["co_change_month"] = co_change["month"]
    v["co_whole_after"] = pct(co_change["whole_number_share"])

    av = ch["annual_validation"]
    v["annual_years"] = n0(av["years"])
    v["annual_first"] = str(av["first_year"])
    v["annual_last"] = str(av["last_year"])
    v["annual_max_abs"] = f2(av["max_abs_difference"])

    # ---------------------------------------------------------------- water
    w = _j("water/summary.json")
    v["w_rows"] = n0(w["rows"])
    v["w_first"] = w["first"][:10]
    v["w_last"] = w["last"][:10]
    v["w_events"] = n0(w["events"])
    v["w_events_dev"] = n0(w["events_dev"])
    v["w_events_test"] = n0(w["events_test"])
    v["w_missing_rows"] = n0(w["missing_rows"])
    v["w_dup_times"] = n0(w["duplicate_local_times"])
    v["w_jump_at"] = w["dst_jump_local_time"][:16]
    v["w_split"] = w["split"][:10]
    wf = _c("water/qa_flag_counts.csv")
    v["w_flat_leit"] = n0(wf[(wf["code"] == "FLAT") & (wf["series"] == "Leit")]["flags"].sum())
    v["w_event_minutes_test"] = n0(w["event_minutes_test"])
    wd = _c("water/event_detection.csv")
    wt = wd[wd["period"].str.startswith("test")].copy()
    wt["Precision"] = wt["precision"].map(f3)
    wt["Recall"] = wt["recall"].map(f3)
    wt["F1 (official metric)"] = wt["f1"].map(f3)
    wt["Events caught"] = [f"{int(a)} of {int(b)}" for a, b in zip(wt["events_detected"], wt["events"])]
    wt["Median delay (min)"] = wt["median_delay_min"].map(lambda x: f"{x:.0f}" if pd.notna(x) else "-")
    wt["False alarm episodes per day"] = wt["false_episodes_per_day"].map(f2)
    t["water"] = md_table(wt[["method", "Precision", "Recall", "F1 (official metric)", "Events caught",
                              "Median delay (min)", "False alarm episodes per day"]].rename(columns={"method": "Method"}))
    ws = _c("water/iforest_seeds.csv")
    v["w_seeds"] = n0(len(ws))
    v["w_seed_f1_min"] = f3(ws["f1_test"].min())
    v["w_seed_f1_max"] = f3(ws["f1_test"].max())
    v["w_seed_f1_median"] = f3(ws["f1_test"].median())
    v["w_seed_dev_min"] = f3(ws["f1_dev"].min())
    v["w_seed_dev_max"] = f3(ws["f1_dev"].max())
    every = ws["events_detected"] == ws["events"]
    v["w_seeds_all"] = n0(every.sum())
    v["w_seeds_all_fa_min"] = f2(ws.loc[every, "false_episodes_per_day"].min())
    v["w_seeds_all_fa_max"] = f2(ws.loc[every, "false_episodes_per_day"].max())
    v["w_seeds_rest"] = n0((~every).sum())
    v["w_seeds_rest_ev_min"] = n0(ws.loc[~every, "events_detected"].min())
    v["w_seeds_rest_ev_max"] = n0(ws.loc[~every, "events_detected"].max())
    v["w_seeds_rest_f1_min"] = f3(ws.loc[~every, "f1_test"].min())
    v["w_seeds_rest_f1_max"] = f3(ws.loc[~every, "f1_test"].max())
    wg = _c("water/f1_gain_over_rule.csv").set_index("method").loc["isolation forest"]
    v["w_gain_lo"] = f3(wg["ci_low"])
    v["w_gain_hi"] = f3(wg["ci_high"])
    wr = wt[wt["method"].str.startswith("rule")].iloc[0]
    v["w_rule_f1"] = f3(wr["f1"])
    v["w_rule_events"] = f"{int(wr['events_detected'])} of {int(wr['events'])}"
    v["w_rule_fa"] = f2(wr["false_episodes_per_day"])
    wrob_dev = wd[(wd["method"] == "robust z") & (wd["period"] == "development")].iloc[0]
    wrob_te = wt[wt["method"] == "robust z"].iloc[0]
    v["w_rob_dev_f1"] = f3(wrob_dev["f1"])
    v["w_rob_test_f1"] = f3(wrob_te["f1"])

    # ---------------------------------------------------------------- inventory
    inv = _j("inventory/summary.json")
    nat = inv["edgar_national_2022_t"]
    v["inv_so2_2022"] = kt(nat["SO2"])
    v["inv_nox_2022"] = kt(nat["NOx"])
    v["inv_pm25_2022"] = kt(nat["PM2.5"])
    v["inv_nmvoc_2022"] = kt(nat["NMVOC"])
    v["inv_co_2022"] = kt(nat["CO"])
    shares = inv["so2_2022_sector_shares"]
    top3 = list(shares.items())[:3]
    v["inv_so2_top3"] = "; ".join(f"{k.split(' - ')[0].lower()} {pct(x, 0)}" for k, x in top3)
    v["inv_2007_edgar"] = kt(inv["so2_2007_edgar_t"])
    v["inv_2007_pub"] = kt(inv["so2_2007_published_t"])
    v["inv_2007_ratio"] = f2(inv["so2_2007_ratio"])
    comp = _c("inventory/so2_2007_edgar_vs_published.csv")
    comp["Published 2007 (t)"] = comp["nea_2007_t"].map(n0)
    comp["EDGAR 2007 (t)"] = comp["edgar_2007_t"].map(n0)
    comp["EDGAR / published"] = comp["edgar_over_nea"].map(f2)
    t["so2_2007"] = md_table(comp[["category", "Published 2007 (t)", "EDGAR 2007 (t)", "EDGAR / published"]]
                             .rename(columns={"category": "Category"}))
    v["inv_2007_land_ratio"] = f2(inv["so2_2007_land_sources_ratio"])
    v["inv_2007_land_pub"] = kt(inv["so2_2007_land_sources_published_t"])
    v["inv_domain_so2"] = kt(inv["domain_so2_2022_t"])
    v["inv_domain_ratio"] = f1(inv["domain_over_national_so2_2022"])
    v["inv_domain_ship_share"] = pct(inv["domain_so2_ship_share_2022"], 0)
    v["inv_ship_2019"] = kt(inv["domain_so2_2019_ship_t"])
    v["inv_ship_2022"] = kt(inv["domain_so2_2022_ship_t"])
    v["inv_ship_change"] = pct(-inv["domain_so2_ship_change_2019_2022"], 0)
    v["inv_land_so2"] = kt(inv["land_so2_2022_t"])
    v["inv_hyp_nox"] = n0(inv["hypothetical_nox_t"])
    v["inv_hyp_share"] = pct(inv["hypothetical_nox_share_of_national_2022"], 2)
    v["inv_rows"] = n0(inv["inventory_rows"])
    v["inv_cells"] = n0(inv["domain_cells"])
    for k in ("REAL", "DERIVED", "ASSUMPTION"):
        v[f"inv_rows_{k.lower()}"] = n0(inv["rows_by_label"].get(k, 0))

    # ---------------------------------------------------------------- met and dispersion
    m24 = _j("met/summary_2024.json")
    m19 = _j("met/summary_2019.json")
    v["met_usable"] = pct(m24["usable_share"])
    v["met_hours"] = n0(m24["usable_hours"])
    v["met_primary_hours"] = n0(m24["hours_by_station"].get("S117", 0))
    v["met_mean_ws"] = f2(m24["mean_wind_speed_ms"])
    v["met_calm"] = pct(m24["calm_share_below_1ms"], 0)
    v["calm_threshold"] = f"{m24['calm_threshold_ms']:g}"
    sf = m24["stability_frequency"]
    v["met_stab"] = ", ".join(f"{k} {pct(x, 0)}" for k, x in sf.items())
    v["met_ef"] = pct(m24["stability_share_stable_EF"], 0)
    v["changi_km"] = n0(m24["changi_distance_km"])
    v["met_ceiling_agree"] = pct(m24["ceiling_isd_vs_layers_agreement"], 0)
    v["met_ceiling_changed"] = pct(m24["stability_changed_by_isd_ceiling_field"], 1)
    v["met19_corr"] = f2(m19["s24_vs_changi_metar_wind"]["corr"])
    v["met19_hours"] = n0(m19["s24_vs_changi_metar_wind"]["hours"])
    v["met19_mean_s24"] = f2(m19["s24_vs_changi_metar_wind"]["mean_s24"])
    v["met19_mean_metar"] = f2(m19["s24_vs_changi_metar_wind"]["mean_metar"])
    comp24 = _c("met/station_completeness_2024.csv").set_index("station_id")
    v["s24_wind_2024"] = pct(comp24.loc["S24", "wind-speed"], 1)
    v["s24_temp_2024"] = pct(comp24.loc["S24", "air-temperature"], 1)
    hw = _j("met/haze_wind_summary.json")
    v["cpf_threshold"] = f1(hw["threshold_ugm3"])
    v["cpf19_e_se"] = pct(hw["share_high_hours_E_SE_2019"], 0)
    v["cpf23_se"] = pct(hw["share_high_hours_SE_2023"], 0)
    v["cpf_w_nw"] = n0(hw["high_hours_from_W_NW_both_windows"])
    v["cpf_high_2019"] = n0(hw["high_hours_2019"])
    v["cpf_high_2023"] = n0(hw["high_hours_2023"])

    vs = _j("dispersion/verification_summary.json")
    v["ver_checks"] = n0(vs["checks"])
    v["ver_passed"] = n0(vs["passed"])
    v["ver_screen3"] = n0(vs["screen3_checks"])
    v["ver_turner"] = n0(vs["turner_checks"])
    v["ver_screen3_max"] = pct(vs["screen3_max_abs_rel_error"], 2)
    v["ver_turner_problems"] = n0(vs["turner_problems"])
    v["ver_graph_max"] = pct(vs["graph_max_abs_rel_error"], 1)
    ds = _j("dispersion/summary_2024.json")
    v["d_q"] = f2(ds["emission_rate_gs"])
    v["wind_floor"] = f"{ds['wind_floor_ms']:g}"
    v["d_max1h"] = f1(ds["max_1h_land"])
    v["d_max1h_dist"] = f1(ds["max_1h_land_distance_m"] / 1000)
    v["d_max1h_bearing"] = n0(ds["max_1h_land_bearing_deg"])
    v["d_max1h_stab"] = ds["max_1h_land_stability"]
    v["d_max1h_wind"] = f2(ds["max_1h_land_wind_ms"])
    v["d_max1h_hour"] = ds["max_1h_land_hour"][:16]
    v["d_p999"] = f1(ds["p999_1h_land_max"])
    v["d_annual"] = f2(ds["annual_mean_land_max"])
    v["d_annual_dist"] = f1(ds["annual_mean_land_max_distance_m"] / 1000)
    v["d_share_1h"] = pct(ds["max_1h_land_share_of_no2_target"], 0)
    v["d_share_annual"] = pct(ds["annual_mean_land_share_of_no2_target"], 1)
    v["d_screen"] = f1(ds["screen_worst_case_1h"])
    v["d_screen_stab"] = ds["screen_worst_case"]["stability"]
    v["d_screen_u"] = f1(ds["screen_worst_case"]["u10"])
    v["d_screen_x"] = f1(ds["screen_worst_case"]["x_m"] / 1000)
    v["d_receptors"] = n0(ds["receptors"])
    v["d_land_receptors"] = n0(ds["land_receptors"])
    v["d_step"] = n0(ds["grid_step_m"])
    v["d_half"] = n0(ds["grid_half_width_m"] / 1000)
    v["d_hours"] = n0(ds["hours_modelled"])
    sd = _c("dispersion/sensitivity_2024.csv")
    base = sd.iloc[0]
    sd2 = sd.iloc[1:].copy()
    sd2["Highest 1-h on land (ug/m3)"] = sd2["max_1h_land"].map(f1)
    sd2["Change (1-h)"] = sd2["max_1h_land_change_pct"].map(lambda x: f"{x:+.0f}%")
    sd2["Highest annual mean on land (ug/m3)"] = sd2["max_annual_mean_land"].map(f2)
    sd2["Change (annual)"] = sd2["max_annual_mean_land_change_pct"].map(lambda x: f"{x:+.0f}%")
    t["sensitivity"] = md_table(sd2[["case", "Highest 1-h on land (ug/m3)", "Change (1-h)",
                                     "Highest annual mean on land (ug/m3)", "Change (annual)"]].rename(columns={"case": "Case"}))
    v["sens_base_1h"] = f1(base["max_1h_land"])
    v["sens_base_annual"] = f2(base["max_annual_mean_land"])
    big = sd2.reindex(sd2["max_1h_land_change_pct"].abs().sort_values(ascending=False).index).iloc[0]
    v["sens_top_case"] = big["case"]
    v["sens_top_change"] = f"{big['max_1h_land_change_pct']:+.0f}%"
    rural = sd2[sd2["case"].str.startswith("rural")].iloc[0]
    v["sens_rural_annual"] = f"{rural['max_annual_mean_land_change_pct']:+.0f}%"

    # ---------------------------------------------------------------- provenance, tests, mutation
    pv = _j("provenance_summary.json")
    v["prov_inputs"] = n0(pv["inputs"])
    for k, n in pv["inputs_by_label"].items():
        v[f"prov_{k.lower()}"] = n0(n)
    prov = pd.read_csv(config.DATA / "provenance.csv")
    t["provenance"] = md_table(prov[["input_id", "input", "label", "used_for", "source"]].rename(columns={
        "input_id": "ID", "input": "Input", "label": "Label", "used_for": "Used for", "source": "Source"}))
    # written by scripts/mutation_test.py; before its first run the README shows "n/a"
    if (R / "test_summary.json").exists() and (R / "mutation_report.json").exists():
        tr = _j("test_summary.json")
        mu = _j("mutation_report.json")
        v["tests"] = n0(tr["tests"])
        v["mut_total"] = n0(mu["total"])
        v["mut_killed"] = n0(mu["killed"])
        v["mut_equivalent"] = n0(mu["equivalent"])
        v["mut_score"] = pct(mu["score"], 0)
    else:
        for k in ("tests", "mut_total", "mut_killed", "mut_equivalent", "mut_score"):
            v[k] = "n/a"
    return v, t


PLACEHOLDER = re.compile(r"\{\{(table:)?([a-z0-9_]+)\}\}")


def render(template: str, v: dict, t: dict) -> str:
    def sub(m):
        name = m.group(2)
        src = t if m.group(1) else v
        if name not in src:
            raise KeyError(f"no value for placeholder {m.group(0)}")
        return str(src[name])
    return PLACEHOLDER.sub(sub, template)


def write() -> str:
    v, t = build()
    text = render(TEMPLATE.read_text(encoding="utf-8"), v, t)
    README.write_text(text, encoding="utf-8", newline="\n")
    return text
