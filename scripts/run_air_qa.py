"""Air monitoring QA: writes results/air/* and the air part of the flag audit log.

Needs the cache filled by `python scripts/fetch_data.py datasets air-api`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from envqa import airqa, audit, config, detectors, evaluate, qaflags, util  # noqa: E402

OUT = config.RESULTS / "air"


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log = audit.AuditLog()

    # ---------------------------------------------------------------- archive and feed
    archive, ts_flags, repairs = airqa.load_archive()
    log.add(ts_flags, method="rule", stage="archive")
    feed, feed_long, feed_flags = airqa.load_feed()
    log.add(feed_flags, method="rule", stage="feed")

    # confirm timestamp repairs against the feed
    rep_rows = []
    raw = airqa.air.read_archive_raw(airqa.air.archive_path("historical_1hr_pm25"))
    for _, f in repairs.iterrows():
        row = int(f["detail"].split(":")[0].split()[1])
        t = pd.Timestamp(f["detail"].split("-> ")[1])
        vals = raw.loc[row, list(config.REGIONS)].astype(float).to_numpy()
        fv = feed.loc[t, list(config.REGIONS)].to_numpy() if t in feed.index else np.full(5, np.nan)
        status = ("confirmed by feed" if np.all(fv == vals) else
                  "feed has no reading" if np.all(np.isnan(fv)) else "feed disagrees")
        rep_rows.append({"row": row, "original_text": raw.loc[row, "timestamp_text"], "repaired": t,
                         "values": " ".join(f"{v:g}" for v in vals), "feed_check": status})
    rep_df = pd.DataFrame(rep_rows)
    util.write_csv(rep_df, OUT / "timestamp_repairs.csv")

    # ---------------------------------------------------------------- archive vs feed (revisions)
    labels, comparable, diff = airqa.revision_labels(feed, archive)
    feed_span = feed.loc[: pd.Timestamp(config.API_END) + pd.Timedelta(days=1)]
    full_idx = pd.date_range(pd.Timestamp("2016-03-01 01:00"), pd.Timestamp(config.API_END) + pd.Timedelta(days=1), freq="h")
    feed_missing_hours = int(feed.reindex(full_idx).isna().all(axis=1).sum())
    n_comp = int(comparable.sum().sum())
    ident = int(((diff == 0) & comparable).sum().sum())
    lat = feed_long.drop_duplicates("timestamp")
    lat = (lat["update_timestamp"] - lat["timestamp"]) / pd.Timedelta(minutes=1)
    by_year = pd.DataFrame({
        "year": sorted(set((labels.index - pd.Timedelta(hours=1)).year)),
    })
    yr = (labels.index - pd.Timedelta(hours=1)).year
    by_year["comparable_cells"] = [int(comparable[yr == y].sum().sum()) for y in by_year["year"]]
    for thr in (5, 10, 20):
        lab_t = (diff.abs() >= thr) & comparable
        by_year[f"revised_ge_{thr}"] = [int(lab_t[yr == y].sum().sum()) for y in by_year["year"]]
    util.write_csv(by_year, OUT / "revisions_by_year.csv")
    top = diff.where(labels).stack().rename("feed_minus_archive").reset_index()
    top.columns = ["timestamp", "region", "feed_minus_archive"]
    top["feed"] = [feed.loc[t, r] for t, r in zip(top["timestamp"], top["region"])]
    top["archive"] = top["feed"] - top["feed_minus_archive"]
    top = top.reindex(top["feed_minus_archive"].abs().sort_values(ascending=False).index)
    util.write_csv(top.head(25), OUT / "largest_revisions.csv")
    channel = {
        "archive_rows": int(len(raw)), "archive_hours_after_repair": int(archive.notna().any(axis=1).sum()),
        "archive_first_hour": archive.index.min(), "archive_last_hour": archive.index.max(),
        "archive_last_day": (archive.index.max() - pd.Timedelta(hours=1)).date().isoformat(),
        "archive_missing_values": int(archive.isna().sum().sum()),
        "timestamp_flags": ts_flags["code"].value_counts().to_dict(),
        "repairs": int(len(rep_df)), "repairs_confirmed_by_feed": int((rep_df["feed_check"] == "confirmed by feed").sum()),
        "repairs_feed_missing": int((rep_df["feed_check"] == "feed has no reading").sum()),
        "feed_first_hour": feed.index.min(), "feed_last_hour": feed.index.max(),
        "feed_missing_hours_from_2016_03": feed_missing_hours,
        "feed_expected_hours_from_2016_03": int(len(full_idx)),
        "feed_missing_share": feed_missing_hours / len(full_idx),
        "comparable_cells": n_comp, "identical_cells": ident, "identical_share": ident / n_comp,
        "revised_cells_ge_5": int(((diff.abs() >= 5) & comparable).sum().sum()),
        "revised_cells_ge_10": int(labels.sum().sum()), "revised_cells_ge_20": int(((diff.abs() >= 20) & comparable).sum().sum()),
        "revision_threshold": airqa.REVISION_THRESHOLD,
        "largest_revision": float(top["feed_minus_archive"].abs().max()),
        "largest_revision_at": str(top.iloc[0]["timestamp"]), "largest_revision_region": top.iloc[0]["region"],
        "largest_revision_feed": float(top.iloc[0]["feed"]), "largest_revision_archive": float(top.iloc[0]["archive"]),
        "feed_latency_median_min": float(lat.median()), "feed_latency_p99_min": float(lat.quantile(0.99)),
        "feed_published_over_2h_late": int((lat > 120).sum()), "feed_published_over_1d_late": int((lat > 1440).sum()),
        "feed_stale_midnight_responses": int((feed_flags["code"] == "FEED_STALE").sum()),
    }

    # ---------------------------------------------------------------- rule flags on both channels
    rf_feed = airqa.rule_flags(feed, "feed_pm25")
    rf_arch = airqa.rule_flags(archive, "archive_pm25")
    log.add(rf_feed, method="rule", stage="feed")
    log.add(rf_arch, method="rule", stage="archive")
    counts = []
    for name, f in (("feed", rf_feed), ("archive", rf_arch)):
        for code, n in f["code"].value_counts().items():
            counts.append({"channel": name, "code": code, "flags": int(n)})
    util.write_csv(pd.DataFrame(counts), OUT / "rule_flag_counts.csv")
    copy_runs = []
    arch_copy = qaflags.flagged_mask(rf_arch, archive.index, archive.columns, ["REGION_COPY"])
    for _, r in evaluate.label_runs(arch_copy).iterrows():
        copy_runs.append(r.to_dict())
    util.write_csv(pd.DataFrame(copy_runs), OUT / "archive_copied_region_runs.csv")
    channel["archive_copy_runs"] = len(copy_runs)
    channel["archive_copy_hours"] = int(arch_copy.sum().sum())

    # ---------------------------------------------------------------- fault detectors on the feed
    rows_train = feed.index < airqa.SPLIT
    rows_test = ~rows_train
    rule_m = airqa.rule_mask(rf_feed, feed)
    feat = detectors.air_features(feed)
    best_rob, grid_rob = airqa.tune_robust(feat, labels, comparable, rows_train)
    util.write_csv(grid_rob, OUT / "tuning_robust_train.csv")
    rob_m = detectors.robust_air_flags(feat, k=best_rob["k"], h_c=best_rob["h_c"])
    if_m, if_par, grid_if, if_score = airqa.iforest_pipeline(feat, labels, comparable, rows_train)
    util.write_csv(grid_if, OUT / "tuning_iforest_train.csv")
    gbm_m, gbm_par, grid_gbm, gbm_model = airqa.gbm_pipeline(feat, labels, comparable)
    util.write_csv(grid_gbm, OUT / "tuning_gbm_validation2018.csv")

    methods = {"rule baseline": rule_m, "robust z + CUSUM": rob_m, "rule + robust (union)": rule_m | rob_m,
               "isolation forest": if_m, "gradient boosting (supervised)": gbm_m}
    res = []
    lab_runs = evaluate.label_runs(labels)
    for name, m in methods.items():
        for period, rows in (("train 2016-2018", rows_train), ("test 2019-2026", rows_test)):
            c = airqa.evaluate_cells(m, labels, comparable, rows)
            lr = lab_runs[(lab_runs["start"] >= feed.index[rows].min()) & (lab_runs["start"] <= feed.index[rows].max())]
            d = evaluate.delays_to_flags(m, lr)
            res.append({"method": name, "period": period, **c, "revision_runs": int(len(d)),
                        "runs_detected": int(d["detected"].sum()), "median_delay_h": float(d["delay"].median())
                        if d["detected"].any() else float("nan"),
                        "flags_per_1000_cells": 1000 * float(m[rows].to_numpy()[comparable[rows].to_numpy()].mean())})
        # every detector flag goes to the audit log
        st = airqa.stack(m)
        st = st[st]
        log.add(pd.DataFrame({"dataset": "feed_pm25", "series": st.index.get_level_values(1),
                              "timestamp": st.index.get_level_values(0), "code": "DETECTOR",
                              "value": [feed.at[t, r] for t, r in st.index], "reference": np.nan,
                              "threshold": np.nan, "detail": name}), method=name, stage="feed")
    fd = pd.DataFrame(res)
    util.write_csv(fd, OUT / "fault_detection_revisions.csv")
    # is a gain over the rule baseline larger than chance? (paired bootstrap over held-out months)
    ok = comparable[rows_test].to_numpy()
    month = np.repeat(np.asarray(feed.index[rows_test].to_period("M").astype(str))[:, None], ok.shape[1], axis=1)[ok]
    gains = [{"method": name, **evaluate.f1_gain_interval(m[rows_test].to_numpy()[ok], rule_m[rows_test].to_numpy()[ok],
                                                         labels[rows_test].to_numpy()[ok], month)}
             for name, m in methods.items() if name != "rule baseline"]
    util.write_csv(pd.DataFrame(gains), OUT / "f1_gain_over_rule.csv")
    # the forest is random: repeat fit, threshold choice and scoring for ten seeds (seed 0 is reported)
    seeds = []
    for seed in range(10):
        m, par, _, _ = airqa.iforest_pipeline(feat, labels, comparable, rows_train, seed=seed)
        c = airqa.evaluate_cells(m, labels, comparable, rows_test)
        seeds.append({"seed": seed, "quantile": par["quantile"], "f1_test": c["f1"]})
    util.write_csv(pd.DataFrame(seeds), OUT / "iforest_seeds.csv")
    # sensitivity of the headline test result to the revision threshold
    sens = []
    for thr in (5.0, 10.0, 20.0):
        lab_t, comp_t, _ = airqa.revision_labels(feed, archive, thr)
        for name, m in methods.items():
            c = airqa.evaluate_cells(m, lab_t, comp_t, rows_test)
            sens.append({"threshold": thr, "method": name, "precision": c["precision"], "recall": c["recall"], "f1": c["f1"]})
    util.write_csv(pd.DataFrame(sens), OUT / "fault_detection_threshold_sensitivity.csv")

    # ---------------------------------------------------------------- synthetic faults (archive, test period)
    events = airqa.load_events()
    ev_mask = pd.DataFrame(False, index=archive.index, columns=archive.columns)
    for _, e in events.iterrows():
        ev_mask.loc[(archive.index >= e["start"] - airqa.EVENT_PRE) & (archive.index <= e["end"])] = True
    arch_test_rows = archive.index >= airqa.SPLIT
    faulty, truth, faults = airqa.inject_faults(archive, arch_test_rows, n_per_type=40, seed=20261118, exclude=ev_mask)
    util.write_csv(faults, OUT / "synthetic_faults_injected.csv")
    syn_rows = []
    syn_cells = []
    f_rule = airqa.rule_mask(airqa.rule_flags(faulty, "synthetic"), faulty)
    feat_s = detectors.air_features(faulty)
    f_rob = detectors.robust_air_flags(feat_s, k=best_rob["k"], h_c=best_rob["h_c"])
    X, _ = detectors.iforest_matrix(feat_s)
    X.index = X.index.set_names(["time", "region"])
    # the forest is refit on the same training years of the (unmodified) feed features
    Xtr, _ = detectors.iforest_matrix(feat)
    Xtr.index = Xtr.index.set_names(["time", "region"])
    tr_cells = np.isin(Xtr.index.get_level_values(0), feed.index[rows_train])
    model = detectors.fit_iforest(Xtr, tr_cells, seed=0)
    s_syn = detectors.iforest_score(model, X)
    f_if = (s_syn > if_par["threshold"]).unstack("region").reindex(columns=faulty.columns).fillna(False).astype(bool)
    Xg = airqa.gbm_design(feat_s)
    p_syn = pd.Series(gbm_model.predict_proba(Xg.to_numpy())[:, 1], index=Xg.index)
    f_gbm = (p_syn > gbm_par["threshold"]).unstack("region").reindex(columns=faulty.columns).fillna(False).astype(bool)
    for name, m in (("rule baseline", f_rule), ("robust z + CUSUM", f_rob), ("rule + robust (union)", f_rule | f_rob),
                    ("isolation forest", f_if), ("gradient boosting (supervised)", f_gbm)):
        by, cells = airqa.score_faults(m, truth, faults, arch_test_rows)
        by.insert(0, "method", name)
        syn_rows.append(by)
        syn_cells.append({"method": name, **cells})
    util.write_csv(pd.concat(syn_rows, ignore_index=True), OUT / "synthetic_faults_by_type.csv")
    util.write_csv(pd.DataFrame(syn_cells), OUT / "synthetic_faults_cells.csv")

    # ---------------------------------------------------------------- haze episodes
    arch_train = archive.index < airqa.SPLIT
    best_ep, grid_ep = airqa.tune_episode(archive, events, arch_train)
    util.write_csv(grid_ep, OUT / "tuning_episode_train.csv")
    alarms = {"NEA band rule (>55 in 3+ regions)": airqa.episode_rule(archive),
              "robust CUSUM": airqa.episode_cusum(archive, best_ep["k"], best_ep["h"])}
    per_rows, sum_rows, ep_rows = [], [], []
    for name, al in alarms.items():
        for period, rows in (("train", arch_train), ("test", ~arch_train)):
            ev = events[events["period"] == period]
            per, s, ep = evaluate.match_events(al[rows], ev, pre=airqa.EVENT_PRE)
            per.insert(0, "method", name)
            per = per.merge(ev[["event_id", "start_date", "end_date", "period"]], on="event_id", how="left")
            per_rows.append(per)
            yrs = airqa.years_in(archive.index[rows])
            sum_rows.append({"method": name, "period": period, **s,
                             "false_alarms_per_year": s["false_alarm_episodes"] / yrs})
            ep.insert(0, "method", name)
            ep["period"] = period
            ep["peak_median_pm25"] = [float(airqa.episode_series(archive).loc[a:b].max()) for a, b in zip(ep["start"], ep["end"])]
            ep_rows.append(ep)
        st = al[al]
        log.add(pd.DataFrame({"dataset": "archive_pm25", "series": "regional median", "timestamp": st.index,
                              "code": "EPISODE_ALARM", "value": airqa.episode_series(archive)[st.index].values,
                              "reference": np.nan, "threshold": np.nan, "detail": name}), method=name, stage="archive")
    util.write_csv(pd.concat(per_rows, ignore_index=True), OUT / "episode_events.csv")
    util.write_csv(pd.DataFrame(sum_rows), OUT / "episode_summary.csv")
    util.write_csv(pd.concat(ep_rows, ignore_index=True), OUT / "episode_alarm_episodes.csv")

    # ---------------------------------------------------------------- do fault flags reject real haze data?
    fr = []
    in_ev_test = pd.Series(False, index=feed.index)
    for _, e in events[events["period"] == "test"].iterrows():
        in_ev_test |= (feed.index >= e["start"]) & (feed.index <= e["end"])
    for name, m in methods.items():
        mm = m.reindex(feed.index)
        ok = feed.notna()
        inside = (mm & ok)[in_ev_test & rows_test].sum().sum() / ok[in_ev_test & rows_test].sum().sum()
        outside = (mm & ok)[~in_ev_test & rows_test].sum().sum() / ok[~in_ev_test & rows_test].sum().sum()
        rev_in = (labels & comparable)[in_ev_test & rows_test].sum().sum() / comparable[in_ev_test & rows_test].sum().sum()
        fr.append({"method": name, "flag_rate_in_haze": float(inside), "flag_rate_outside_haze": float(outside),
                   "revision_rate_in_haze": float(rev_in)})
    util.write_csv(pd.DataFrame(fr), OUT / "flags_during_haze.csv")

    # ---------------------------------------------------------------- PSI consistency and annual validation
    p = config.CACHE / "derived_api_psi_long.parquet"
    psi_long = pd.read_parquet(p) if p.exists() else airqa.air.load_api_long("psi")
    psi_res, psi_flags = airqa.psi_consistency(psi_long, feed)
    # second channel for the 24-h PSI: archive vs real-time feed
    raw_psi = airqa.air.read_archive_raw(airqa.air.archive_path("historical_24hr_psi"))
    ts_psi = airqa.air.parse_archive_timestamps(raw_psi["timestamp_text"])
    fl_psi, rep_psi = qaflags.check_timestamps(ts_psi, pd.Timedelta(hours=1), "archive_psi", raw_psi["timestamp_text"])
    log.add(fl_psi, method="rule", stage="archive")
    arc_psi = raw_psi[list(config.REGIONS)].apply(lambda s: pd.to_numeric(s, errors="coerce")).astype(float)
    arc_psi.index = rep_psi.values
    arc_psi = arc_psi[arc_psi.index.notna() & ~arc_psi.index.duplicated()]
    feed_psi = airqa.air.api_wide(psi_long, "psi_twenty_four_hourly")
    common = feed_psi.index.intersection(arc_psi.index)
    fa, aa = feed_psi.loc[common, list(config.REGIONS)], arc_psi.loc[common, list(config.REGIONS)]
    okp = fa.notna() & aa.notna()
    channel["psi_archive_timestamp_flags"] = fl_psi["code"].value_counts().to_dict()
    channel["psi_archive_vs_feed_cells"] = int(okp.sum().sum())
    channel["psi_archive_vs_feed_identical_share"] = float(((fa == aa) & okp).sum().sum() / okp.sum().sum())
    channel["psi_archive_vs_feed_differ_gt5"] = int((((fa - aa).abs() > 5) & okp).sum().sum())
    log.add(psi_flags, method="rule", stage="feed")
    util.write_json(psi_res, OUT / "psi_consistency.json")
    av = airqa.annual_validation(archive)
    util.write_csv(av, OUT / "annual_mean_validation.csv", float_format="%.2f")
    dup = airqa.duplicate_rows_in_annual()
    channel["annual_tables"] = dup
    channel["annual_validation"] = {"years": int(len(av)), "first_year": int(av["year"].min()),
                                    "last_year": int(av["year"].max()),
                                    "max_abs_difference": float(av["difference"].abs().max())}

    # ---------------------------------------------------------------- derived aggregates (committed)
    daily = archive.copy()
    daily.index = (daily.index - pd.Timedelta(hours=1)).normalize()
    daily = daily.groupby(level=0).agg(["mean", "max", "count"])
    daily.columns = [f"{a}_{b}" for a, b in daily.columns]
    daily.index.name = "date"
    util.write_csv(daily.reset_index(), config.DATA / "derived" / "pm25_daily_by_region.csv", float_format="%.1f")

    summary = {
        "channels": channel,
        "rules": airqa.RULES,
        "robust_params": best_rob, "iforest_params": if_par, "gbm_params": gbm_par, "episode_params": best_ep,
        "robust_window_days": 720 / 24, "episode_window_days": 720 / 24,
        "event_pre_hours": airqa.EVENT_PRE / pd.Timedelta(hours=1),
        "labelled_episodes": int(len(events)), "labelled_episodes_test": int((events["period"] == "test").sum()),
        "split_first_test_hour": airqa.SPLIT,
        "runtime_s": time.time() - t0,
    }
    util.write_json(summary, OUT / "summary.json")
    log.write(config.RESULTS / "audit" / "air_flag_log.csv.gz")
    util.write_json(log.summary(), config.RESULTS / "audit" / "air_flag_log_summary.json")
    figures(archive, feed, events, alarms, methods, top)
    print("air QA done in %.0f s" % (time.time() - t0))


def figures(archive, feed, events, alarms, methods, top):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from envqa import plotstyle as ps
    ps.apply()
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    # 1. the September 2019 haze: regional median, NEA band, labelled window, alarms
    w0, w1 = pd.Timestamp("2019-09-01"), pd.Timestamp("2019-10-06")
    med = airqa.episode_series(archive).loc[w0:w1]
    e = events[events["event_id"] == "H2019-09"].iloc[0]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.axvspan(e["start"], e["end"], color=ps.SHADE, alpha=0.6, lw=0, label="labelled episode (public records)")
    ax.plot(med.index, med.values, color=ps.TEXT2, lw=1.0, label="median of 5 regions, 1-h PM2.5")
    ax.axhline(55, color=ps.TEXT2, lw=0.8, ls="--")
    ax.text(w0, 57, "NEA 1-h PM2.5 Band II starts above 55", fontsize=7, color=ps.TEXT2)
    import matplotlib.dates as mdates
    for j, (name, al) in enumerate(alarms.items()):
        a = al.loc[w0:w1]
        tt = a.index[a.to_numpy()]
        ax.plot(tt, np.full(len(tt), -8.0 - 9 * j), "|", color=ps.CAT[j], markersize=7, label=f"alarm: {name}")
    ax.set_ylim(-26, float(med.max()) * 1.1)
    ax.set_yticks([v for v in ax.get_yticks() if 0 <= v <= float(med.max()) * 1.1])
    ax.set_ylabel("ug/m3")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_title("September 2019 haze: episode alarms (bottom rows) against the labelled window")
    ax.legend(loc="upper right", ncol=1)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "air_haze_2019.png", dpi=110)
    plt.close(fig)
    # 2. the largest revision: real-time feed vs archive for that region, with detector flags
    t = pd.Timestamp(top.iloc[0]["timestamp"])
    r = top.iloc[0]["region"]
    a0, a1 = t - pd.Timedelta(hours=36), t + pd.Timedelta(hours=36)
    others = archive.loc[a0:a1].drop(columns=r).median(axis=1)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(others.index, others.values, color=ps.SHADE, lw=2.0, label="archive, median of the other regions")
    ax.plot(feed.loc[a0:a1].index, feed.loc[a0:a1, r], color=ps.CAT[1], lw=1.2, label=f"real-time feed, {r}")
    ax.plot(archive.loc[a0:a1].index, archive.loc[a0:a1, r], color=ps.CAT[0], lw=1.2, label=f"archive (revised), {r}")
    shapes = {"rule baseline": ("o", 9), "robust z + CUSUM": ("s", 12), "isolation forest": ("^", 15)}
    for name, (mk, size) in shapes.items():
        mm = methods[name].loc[a0:a1, r]
        tt = mm.index[mm.to_numpy()]
        # identity by marker shape (the two lines already use colour slots 1 and 2)
        ax.plot(tt, feed.loc[tt, r], mk, ms=size, mfc="none", mec=ps.TEXT, mew=1.0, label=f"flag: {name}")
    ax.set_ylabel("ug/m3")
    ax.set_title(f"Largest revision in the record ({t:%d %b %Y %H:%M}, {r}): feed vs archive")
    ax.legend(loc="upper left", ncol=1)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "air_largest_revision.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
