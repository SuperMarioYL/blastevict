"""Version-consistency tests: every version surface must carry one version.

Reads only stdlib-parseable surfaces (tomllib, JSON, the shipped text/artifacts,
the package attribute, report JSON) — no external binaries, safe on any GH
runner with Python 3.12.

Version drift is this project's recurring defect, so every surface a user can
see is asserted: the package attribute, pyproject, VERSION, both README badges
(the non-default locale is the one that used to go stale), the site's
content_version, the recorded demo artifacts and the report JSON.
"""

import json
import re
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


def test_readme_badge_in_every_locale_carries_the_version():
    for name in ("README.md", "README.zh-CN.md"):
        text = (ROOT / name).read_text()
        match = re.search(r"badge/blastevict-v(\d+\.\d+\.\d+)-", text)
        assert match, f"{name}: no blastevict version badge"
        assert match.group(1) == blastevict.__version__, f"{name}: stale badge"


def test_site_content_version_is_current():
    meta = json.loads((ROOT / "web" / "site.json").read_text())["meta"]
    # The site key keeps this repo's v-prefixed style.
    assert meta["content_version"] == f"v{blastevict.__version__}"


def test_changelog_head_matches_package_version():
    """The release history is a user-facing surface; its head must not drift."""
    text = (ROOT / "CHANGELOG.md").read_text()
    match = re.search(r"^## \[v?(\d+\.\d+\.\d+)\]", text, re.MULTILINE)
    assert match, "CHANGELOG.md: no version heading"
    assert match.group(1) == blastevict.__version__, "CHANGELOG.md: stale head entry"


def test_demo_artifacts_carry_the_version():
    demo = json.loads((ROOT / "docs" / "demo-results.json").read_text())
    assert demo["version"] == blastevict.__version__
    banner = f"blastevict v{blastevict.__version__}"
    assert banner in (ROOT / "assets" / "demo.cast").read_text()
    for name in ("demo-light.svg", "demo-dark.svg"):
        assert banner in (ROOT / "assets" / name).read_text(), name


def test_report_json_carries_package_version():
    report = build_report(Session(source="<test>"), [])
    assert report.to_dict()["version"] == blastevict.__version__
