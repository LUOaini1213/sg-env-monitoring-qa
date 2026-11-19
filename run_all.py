"""Run every pipeline in order, then render the README.

    python run_all.py              # everything (needs the cache from scripts/fetch_data.py)
    python run_all.py --readme     # only re-render README.md from results/

Tests and mutation testing are separate: `python -m pytest`, `python scripts/mutation_test.py`.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ["scripts/run_air_qa.py"],
    ["scripts/run_met.py", "2019"],
    ["scripts/run_met.py", "2024"],
    ["scripts/run_source_direction.py"],
    ["scripts/run_inventory.py"],
    ["scripts/run_dispersion.py", "2024"],
    ["scripts/run_water_qa.py"],
    ["scripts/run_checks.py"],
]


def run(args):
    t0 = time.time()
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f"   done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    if "--readme" not in sys.argv:
        for step in STEPS:
            run(step)
    run(["scripts/render_readme.py"])
