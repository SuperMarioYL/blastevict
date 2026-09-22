"""Version-consistency tests: every version surface must carry one version.

Reads only stdlib-parseable surfaces (tomllib, VERSION file, package attr,
report JSON) — no external binaries, safe on any GH runner with Python 3.12.
"""

import tomllib
from pathlib import Path

import blastevict
from blastevict.ingest import Session
from blastevict.report import build_report

ROOT = Path(__file__).resolve().parents[1]


def test_version_consistent_across_surfaces():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["version"] == blastevict.__version__
    assert (ROOT / "VERSION").read_text().strip() == blastevict.__version__


def test_report_json_carries_package_version():
    report = build_report(Session(source="<test>"), [])
    assert report.to_dict()["version"] == blastevict.__version__
