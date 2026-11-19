import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIX = ROOT / "tests" / "fixtures"


def pytest_configure(config):
    config.addinivalue_line("markers", "golden: reads committed results or README (excluded from mutation runs)")


@pytest.fixture
def fix():
    return FIX
