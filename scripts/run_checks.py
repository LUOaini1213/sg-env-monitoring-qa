"""Verification table for the plume/PSI code and the provenance summary.

Writes results/dispersion/verification.csv, results/dispersion/verification_summary.json and
results/provenance_summary.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from envqa import config, util, verification  # noqa: E402

LABELS = ("REAL", "DERIVED", "ASSUMPTION", "ILLUSTRATIVE", "SYNTHETIC")


def main():
    v = verification.run_all()
    util.write_csv(v, config.RESULTS / "dispersion" / "verification.csv", float_format="%.6g")
    printed = v[v["tolerance"].str.startswith("same")]
    graph = v[~v["tolerance"].str.startswith("same")]
    util.write_json({
        "checks": int(len(v)), "passed": int(v["pass"].sum()),
        "screen3_checks": int(v["source"].str.startswith("SCREEN3").sum()),
        "turner_checks": int(v["source"].str.startswith("Turner").sum()),
        "printed_checks": int(len(printed)),
        "printed_max_abs_rel_error": float(printed["rel_error"].abs().max()),
        "screen3_max_abs_rel_error": float(v[v["source"].str.startswith("SCREEN3")]["rel_error"].abs().max()),
        "turner_problems_max_abs_rel_error": float(printed[printed["source"].str.startswith("Turner")]["rel_error"].abs().max()),
        "turner_problems": int(len(printed[printed["source"].str.startswith("Turner")])),
        "graph_checks": int(len(graph)), "graph_max_abs_rel_error": float(graph["rel_error"].abs().max()),
    }, config.RESULTS / "dispersion" / "verification_summary.json")
    prov = pd.read_csv(config.DATA / "provenance.csv")
    bad = prov[~prov["label"].isin(LABELS)]
    if len(bad):
        raise SystemExit(f"unknown provenance labels: {bad['label'].tolist()}")
    inv = pd.read_csv(config.DATA / "inventory" / "singapore_inventory.csv")
    pub = pd.read_csv(config.DATA / "inputs" / "published_figures.csv")
    src = pd.read_csv(config.DATA / "inputs" / "hypothetical_source.csv")
    util.write_json({
        "inputs": int(len(prov)),
        "inputs_by_label": {k: int((prov["label"] == k).sum()) for k in LABELS},
        "inventory_rows_by_label": {k: int((inv["label"] == k).sum()) for k in LABELS},
        "published_figures_by_label": {k: int((pub["label"] == k).sum()) for k in LABELS},
        "source_parameters_by_label": {k: int((src["label"] == k).sum()) for k in LABELS},
    }, config.RESULTS / "provenance_summary.json")
    write_manifests()
    print(v["pass"].value_counts().to_dict())


def write_manifests():
    """Copy the cache manifests (file, size, SHA-256, retrieval time) into data/manifest/ and
    summarise the per-day API downloads (count and bytes per endpoint and year)."""
    out = config.DATA / "manifest"
    for group in ("datagov_datasets", "gecco2018", "noaa_isd", "edgar_v81"):
        p = config.CACHE / group / "manifest.json"
        if p.exists():
            items = sorted(util.read_json(p), key=lambda e: e.get("file", ""))
            util.write_json(items, out / f"{group}.json")
    rows = []
    root = config.CACHE / "datagov_v1"
    if root.exists():
        for ep in sorted(d.name for d in root.iterdir() if d.is_dir()):
            for yd in sorted(d for d in (root / ep).iterdir() if d.is_dir()):
                files = list(yd.glob("*.json.gz"))
                rows.append({"endpoint": ep, "year": int(yd.name), "files": len(files),
                             "gzip_bytes": int(sum(f.stat().st_size for f in files))})
    if rows:
        util.write_csv(pd.DataFrame(rows), out / "datagov_v1_files.csv")


if __name__ == "__main__":
    main()
