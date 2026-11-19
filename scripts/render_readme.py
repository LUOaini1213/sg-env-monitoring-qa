"""Write README.md from docs/README.template.md and the files in results/."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from envqa import report  # noqa: E402

if __name__ == "__main__":
    report.write()
    print("README.md written")
