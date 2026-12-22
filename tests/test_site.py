"""The project page shows results: they must be the committed ones."""

import importlib.util
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"


def test_site_numbers_match_the_committed_runs():
    spec = importlib.util.spec_from_file_location("build_data", SITE / "build_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert len(module.FAULTS) == 21
    written = (SITE / "js" / "runs.js").read_text(encoding="utf-8")
    assert written == module.build(), "run python site/build_data.py"
