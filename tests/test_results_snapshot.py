"""Consistency checks on the committed results (golden: skipped by the mutation runs)."""
import json
import subprocess
import sys

import pandas as pd
import pytest

from envqa import audit, config, qaflags

pytestmark = pytest.mark.golden
R = config.RESULTS


def test_verification_table_passes():
    v = pd.read_csv(R / "dispersion" / "verification.csv")
    assert v["pass"].all() and len(v) >= 50


def test_audit_logs_are_complete_and_coded():
    known = set(qaflags.FLAGS)
    for name in ("air_flag_log.csv.gz", "water_flag_log.csv.gz", "met_flag_log_2024.csv.gz"):
        log = audit.read(R / "audit" / name)
        assert len(log) > 0
        assert log["flag_id"].is_unique and log["flag_id"].tolist() == list(range(1, len(log) + 1))
        assert set(log["code"]) <= known
        assert set(log["action"]) <= {"repaired", "excluded", "review", "recorded"}
        summary = json.loads((R / "audit" / name.replace(".csv.gz", "_summary.json")).read_text())
        assert summary["flags"] == len(log)


def test_air_summary_is_consistent():
    s = json.loads((R / "air" / "summary.json").read_text())
    ch = s["channels"]
    assert ch["repairs"] == ch["repairs_confirmed_by_feed"] + ch["repairs_feed_missing"]
    assert ch["revised_cells_ge_20"] <= ch["revised_cells_ge_10"] <= ch["revised_cells_ge_5"]
    assert 0 < ch["identical_share"] <= 1
    fd = pd.read_csv(R / "air" / "fault_detection_revisions.csv")
    assert set(fd["period"]) == {"train 2016-2018", "test 2019-2026"}


def test_inventory_summary_matches_table():
    s = json.loads((R / "inventory" / "summary.json").read_text())
    inv = pd.read_csv(config.DATA / "inventory" / "singapore_inventory.csv")
    assert s["inventory_rows"] == len(inv)
    assert s["rows_by_label"] == inv["label"].value_counts().to_dict()


def test_dispersion_outputs():
    s = json.loads((R / "dispersion" / "summary_2024.json").read_text())
    g = pd.read_csv(R / "dispersion" / "receptor_grid_2024.csv")
    assert len(g) == s["receptors"] and int(g["land"].sum()) == s["land_receptors"]
    assert g.loc[g["land"], "max_1h"].max() == pytest.approx(s["max_1h_land"], rel=1e-4)
    assert s["source_on_land"] is True
    # the screening worst case and the hourly maximum should be of the same size
    assert 0.5 < s["max_1h_land"] / s["screen_worst_case_1h"] < 2


def test_seed_zero_is_the_reported_forest():
    for folder, table in (("air", "fault_detection_revisions.csv"), ("water", "event_detection.csv")):
        t = pd.read_csv(R / folder / table)
        t = t[t["period"].str.startswith("test")].set_index("method")
        s = pd.read_csv(R / folder / "iforest_seeds.csv").set_index("seed")
        assert len(s) == 10 and s.loc[0, "f1_test"] == pytest.approx(t.loc["isolation forest", "f1"])
        g = pd.read_csv(R / folder / "f1_gain_over_rule.csv").set_index("method")
        base = t["f1"][t.index.str.startswith("rule baseline")].iloc[0]
        for name, r in g.iterrows():
            assert r["f1_gain"] == pytest.approx(t.loc[name, "f1"] - base)
        # the README says that no gain over the rules is larger than chance
        assert (g["ci_low"] < 0).all() and (g["ci_high"] > 0).all()


def test_no_hourly_airport_observations_are_committed():
    # NOAA's ISD readme: non-US data cannot be redistributed
    files = sorted((config.DATA / "derived").glob("met_hourly_*.csv"))
    assert len(files) == 2
    for f in files:
        cols = pd.read_csv(f, nrows=1).columns
        assert "stability" in cols and not [c for c in cols if "cover" in c or "ceiling_ft" in c]


def test_reported_test_count_is_current():
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(config.ROOT / "tests")],
                         cwd=config.ROOT, capture_output=True, text=True).stdout
    assert json.loads((R / "test_summary.json").read_text())["tests"] == sum("::" in x for x in out.splitlines())


def test_mutation_report():
    m = json.loads((R / "mutation_report.json").read_text())
    assert m["total"] >= 25
    assert m["killed"] + m["equivalent"] == m["total"]
    assert m["restored_clean"] is True
    for x in m["mutants"]:
        if x["status"] == "equivalent":
            assert x.get("reason")
