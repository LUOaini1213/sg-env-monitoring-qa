"""The README is generated: it must equal the render of the template, every number in it must be
found in results/, and the template itself may not hold numbers of its own.

Marked golden: these read the committed results and README, so the mutation runs skip them.
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from envqa import config, report

pytestmark = pytest.mark.golden

README = config.ROOT / "README.md"
TEMPLATE = config.DOCS / "README.template.md"
# a number not glued to a word, a path, a hyphenated term or a clock time
NUM = re.compile(r"(?<![\w.\-/:#])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w\-/:]|\.\d|,\d)")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2})?\b|\b\d{4}-\d{2}\b")
# numbers allowed in the template text itself: the Python version and the licence version
TEMPLATE_ALLOWED = {"3.11", "4.0"}


def results_text_and_numbers():
    texts, nums = [], []
    for p in sorted(config.RESULTS.rglob("*")):
        if p.suffix == ".json":
            t = p.read_text(encoding="utf-8")
            texts.append(t)

            def walk(o):
                if isinstance(o, dict):
                    for v in o.values():
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
                elif isinstance(o, (int, float)) and not isinstance(o, bool):
                    nums.append(float(o))
            walk(json.loads(t))
        elif p.suffix == ".csv":
            t = p.read_text(encoding="utf-8")
            texts.append(t)
            df = pd.read_csv(p)
            for c in df.columns:
                v = pd.to_numeric(df[c], errors="coerce").dropna()
                nums.extend(v.astype(float).tolist())
    return "\n".join(texts), nums


@pytest.fixture(scope="module")
def corpus():
    text, nums = results_text_and_numbers()
    formatted = set()
    for x in set(nums) | {-y for y in nums}:
        for t in (x, 100 * x, x / 1000, x / 1e6):
            for d in range(0, 5):
                formatted.add(f"{t:.{d}f}")
    return text, formatted


def test_readme_is_rendered_from_template_and_results():
    v, t = report.build()
    expected = report.render(TEMPLATE.read_text(encoding="utf-8"), v, t)
    assert README.read_text(encoding="utf-8") == expected, "README.md is stale: run scripts/render_readme.py"


def test_no_unfilled_placeholders():
    assert "{{" not in README.read_text(encoding="utf-8")


def test_every_readme_number_is_in_results(corpus):
    text, formatted = corpus
    readme = README.read_text(encoding="utf-8")
    missing = []
    for m in NUM.finditer(readme):
        tok = m.group(0)
        core = tok.replace(",", "").rstrip("%").lstrip("+")
        if tok in text or core in text:
            continue
        if core in formatted:
            continue
        missing.append(tok)
    assert not missing, f"numbers in README not found in results/: {sorted(set(missing))}"


def test_every_readme_date_is_in_results(corpus):
    text, _ = corpus
    readme = README.read_text(encoding="utf-8")
    missing = [d for d in DATE.findall(readme) if d not in text]
    assert not missing, missing


def test_template_has_no_numbers_of_its_own():
    t = TEMPLATE.read_text(encoding="utf-8")
    t = re.sub(r"\{\{[^}]*\}\}", " ", t)
    t = re.sub(r"\]\([^)]*\)", "]", t)                 # link targets are file names, not numbers
    bad = [m.group(0) for m in NUM.finditer(t)
           if m.group(0) not in TEMPLATE_ALLOWED and not re.fullmatch(r"(19|20)\d\d", m.group(0))]
    assert not bad, f"literal numbers in the template: {bad}"


def test_local_links_exist():
    readme = README.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#]+)\)", readme):
        if target.startswith("http"):
            continue
        assert (config.ROOT / target).exists(), target


def test_read_this_first_note():
    readme = README.read_text(encoding="utf-8")
    for phrase in ("personal portfolio project on public data", "AI assistance", "not affiliated",
                   "not AERMOD"):
        assert phrase in readme
    assert "## Provenance" in readme and "## Limitations" in readme
