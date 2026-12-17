"""Cross-check the published study data without requiring a solver or network."""
import csv
import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_recorded_grid_matches_configuration_and_report():
    examples = ROOT / "examples"
    study = json.loads((examples / "cooler_grid.json").read_text())
    with (examples / "cooler_grid.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 45 and all(r["optimal"] == "True" for r in rows)
    assert [(float(r["feed_P_Pa"]), float(r["cooler_T_K"])) for r in rows] == [
        (p, t) for p in study["axes"]["feed_P_Pa"]["values"]
        for t in study["axes"]["cooler_T_K"]["values"]
    ]
    feasible = [r for r in rows if float(r["y_CH4"]) >= 0.95]
    assert len(feasible) == 16
    best = min(feasible, key=lambda r: abs(float(r["heat_W"])))
    assert float(best["feed_P_Pa"]) == 2250000
    assert float(best["cooler_T_K"]) == 225
    assert float(best["heat_W"]) == pytest.approx(-106330, abs=1)


def test_sample_audit_counts():
    path = ROOT / "docs" / "validation-v0.3.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({r["file"] for r in rows}) == 175
    assert Counter(r.get("mode") for r in rows) == {"strict": 12, "cut": 86, None: 77}
    optimal = [r for r in rows if r.get("optimal")]
    assert Counter(r["mode"] for r in optimal) == {"strict": 7, "cut": 55}
    assert sum(r.get("status", "").startswith("timeout") for r in rows) == 9
    assert all(not r.get("summary") for r in rows if not r.get("optimal"))
    assert sum(r["summary"]["max_abs_dT_K"] <= 1 and r["summary"]["max_rel_dF"] <= 0.01
               for r in optimal) == 48
