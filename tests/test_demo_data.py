"""Check the numbers and recordings shipped on GitHub Pages."""
import json
from pathlib import Path

from scripts.build_demo_data import build


def test_demo_matches_archived_inputs():
    published = Path(__file__).resolve().parents[1] / "docs/study-data.json"
    assert json.loads(published.read_text(encoding="utf-8")) == json.loads(build())


def test_clean_reference_uses_the_same_scenarios():
    results = json.loads(build())["results"]
    for key, settings in results.items():
        panel = key.split("/")[0]
        for setting, data in settings.items():
            clean = results[panel + "/clean"][setting]
            assert clean["n"] == data["n"]
            delta = data["gap"][0] - clean["gap"][0]
            assert abs(delta - data["relative_robustness"][0]) < 2e-6
