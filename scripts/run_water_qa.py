"""Water-quality QA flags and event detectors on GECCO 2018; tuned on the development period
(before 21 Sep 2016) and scored once on the held-out remainder. Writes results/water/*.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from envqa import audit, config, detectors, evaluate, util, water  # noqa: E402

OUT = config.RESULTS / "water"
PERSIST = [0, 15, 30, 60]
K = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0]
Q = [0.95, 0.97, 0.98, 0.99, 0.995, 0.999]


def pick(grid: list[dict]) -> dict:
    return max(grid, key=lambda g: (np.nan_to_num(g["f1"]), -g.get("persist", 0)))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log = audit.AuditLog()
    d0 = water.load()
    d, ts_flags = water.repair_clock(d0)
    log.add(ts_flags, method="rule", stage="water")
    limits = water.rate_limits(d)
    res = water.resolution(d)
    flags = water.qa_flags(d, limits)
    log.add(flags, method="rule", stage="water")
    dev = (d["Time"] < water.SPLIT).to_numpy()
    test = ~dev

    # ---- rule baseline
    raw = water.rule_event_flags(d, flags)
    grid_rule = []
    for L in PERSIST:
        s, _ = water.score_detector(detectors.persist(raw, L), d, dev)
        grid_rule.append({"persist": L, **s})
    best_rule = pick(grid_rule)
    pred_rule = detectors.persist(raw, best_rule["persist"])

    # ---- robust z
    z = water.robust_scores(d, res)
    score = z.max(axis=1)
    grid_rob = []
    for k in K:
        base = score > k
        for L in PERSIST:
            s, _ = water.score_detector(detectors.persist(base, L), d, dev)
            grid_rob.append({"k": k, "persist": L, **s})
    best_rob = pick(grid_rob)
    pred_rob = detectors.persist(score > best_rob["k"], best_rob["persist"])

    # ---- isolation forest, fitted on development rows outside labelled events
    X = water.iforest_features(d, res)
    fit_rows = dev & ~d["EVENT"].to_numpy()

    def forest(seed):
        """Fit with one random seed and choose quantile and persistence on the development period."""
        s_if = detectors.iforest_score(detectors.fit_iforest(X, fit_rows, seed=seed), X)
        grid = []
        for q in Q:
            thr = float(np.nanquantile(s_if[dev].to_numpy(), q))
            base = s_if > thr
            for L in PERSIST:
                s, _ = water.score_detector(detectors.persist(base, L), d, dev)
                grid.append({"quantile": q, "threshold": thr, "persist": L, **s})
        best = pick(grid)
        return detectors.persist(s_if > best["threshold"], best["persist"]), best, grid

    pred_if, best_if, grid_if = forest(0)
    # the forest is random: repeat fit, tuning and scoring for ten seeds (seed 0 is reported)
    seeds = []
    for seed in range(10):
        pred, best, _ = forest(seed)
        s, _ = water.score_detector(pred, d, test)
        seeds.append({"seed": seed, "quantile": best["quantile"], "persist": best["persist"], "f1_dev": best["f1"],
                      "f1_test": s["f1"], "events_detected": s["events_detected"], "events": s["events"],
                      "false_episodes_per_day": s["false_episodes_per_day"]})
    util.write_csv(pd.DataFrame(seeds), OUT / "iforest_seeds.csv")
    # is a gain over the rule baseline larger than chance? (paired bootstrap over held-out days)
    day = d.loc[test, "Time"].dt.strftime("%Y-%m-%d").to_numpy()
    gains = [{"method": name, **evaluate.f1_gain_interval(p[test], pred_rule[test], d.loc[test, "EVENT"], day)}
             for name, p in (("robust z", pred_rob), ("isolation forest", pred_if))]
    util.write_csv(pd.DataFrame(gains), OUT / "f1_gain_over_rule.csv")

    util.write_csv(pd.DataFrame(grid_rule), OUT / "tuning_rule_dev.csv")
    util.write_csv(pd.DataFrame(grid_rob), OUT / "tuning_robust_dev.csv")
    util.write_csv(pd.DataFrame(grid_if), OUT / "tuning_iforest_dev.csv")

    rows, per_all = [], []
    for name, pred in (("rule baseline (range + rate of change)", pred_rule), ("robust z", pred_rob),
                       ("isolation forest", pred_if)):
        for period, r in (("development", dev), ("test (held out)", test)):
            s, per = water.score_detector(pred, d, r)
            rows.append({"method": name, "period": period, **s})
            if period.startswith("test"):
                per.insert(0, "method", name)
                per_all.append(per)
        fl = d.loc[pred.to_numpy(), ["Time"]]
        log.add(pd.DataFrame({"dataset": "gecco2018", "series": "quality variables", "timestamp": fl["Time"],
                              "code": "DETECTOR", "value": np.nan, "reference": np.nan, "threshold": np.nan,
                              "detail": name}), method=name, stage="water")
    util.write_csv(pd.DataFrame(rows), OUT / "event_detection.csv")
    util.write_csv(pd.concat(per_all, ignore_index=True), OUT / "event_detection_per_event_test.csv")

    ev = water.event_table(d)
    ev["period"] = np.where(ev["start"] < water.SPLIT, "development", "test")
    util.write_csv(ev, OUT / "events.csv")
    counts = flags.groupby(["code", "series"]).size().reset_index(name="flags")
    util.write_csv(counts, OUT / "qa_flag_counts.csv")
    summary = {
        "rows": int(len(d)), "first": d["Time"].min(), "last": d["Time"].max(),
        "missing_rows": int(d[list(water.QUALITY)].isna().all(axis=1).sum()),
        "event_minutes": int(d["EVENT"].sum()), "events": int(len(ev)),
        "events_dev": int((ev["period"] == "development").sum()), "events_test": int((ev["period"] == "test").sum()),
        "event_minutes_test": int(d.loc[test, "EVENT"].sum()),
        "clock_backward_jumps": int((ts_flags["code"] == "TS_BACKWARD").sum()),
        "duplicate_local_times": int((ts_flags["code"] == "TS_DUPLICATE").sum()),
        "dst_jump_local_time": str(ts_flags.loc[ts_flags["code"] == "TS_BACKWARD", "timestamp"].iloc[0])
        if (ts_flags["code"] == "TS_BACKWARD").any() else None,
        "rate_limits": limits, "resolution": res,
        "chosen": {"rule": {"persist": best_rule["persist"]},
                   "robust": {"k": best_rob["k"], "persist": best_rob["persist"]},
                   "iforest": {"quantile": best_if["quantile"], "persist": best_if["persist"]}},
        "split": water.SPLIT, "runtime_s": time.time() - t0,
    }
    util.write_json(summary, OUT / "summary.json")
    log.write(config.RESULTS / "audit" / "water_flag_log.csv.gz")
    util.write_json(log.summary(), config.RESULTS / "audit" / "water_flag_log_summary.json")

    # ---- figure: two days of the test period with labels and detector flags
    from envqa import plotstyle as ps
    ps.apply()
    e = ev[ev["period"] == "test"].iloc[0]
    w0, w1 = e["start"] - pd.Timedelta(hours=10), e["start"] + pd.Timedelta(hours=38)
    sel = (d["Time"] >= w0) & (d["Time"] <= w1)
    fig, axes = plt.subplots(4, 1, figsize=(9, 7), sharex=True)
    for ax, c in zip(axes[:3], ("Cl", "pH", "Redox")):
        ax.plot(d.loc[sel, "Time"], d.loc[sel, c], color=ps.TEXT2, linewidth=0.8)
        ax.set_ylabel(c)
        for _, r in ev[(ev["start"] <= w1) & (ev["end"] >= w0)].iterrows():
            ax.axvspan(r["start"], r["end"], color=ps.SHADE, alpha=0.8, lw=0)
    for i, (name, pred) in enumerate((("rule", pred_rule), ("robust z", pred_rob), ("isolation forest", pred_if))):
        tt = d.loc[sel & pred, "Time"]
        axes[3].plot(tt, np.full(len(tt), i), "|", markersize=8, color=ps.CAT[i])
    for _, r in ev[(ev["start"] <= w1) & (ev["end"] >= w0)].iterrows():
        axes[3].axvspan(r["start"], r["end"], color=ps.SHADE, alpha=0.8, lw=0)
    axes[3].set_yticks([0, 1, 2], ["rule", "robust z", "isolation forest"])
    axes[3].set_ylim(-0.5, 2.5)
    axes[0].set_title("GECCO 2018 test period: labelled events (shaded) and detector flags", fontsize=10)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "water_events_example.png", dpi=110)
    plt.close(fig)
    print(pd.DataFrame(rows).to_string())
    print("water done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
