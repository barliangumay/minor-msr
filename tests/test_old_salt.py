"""The results of studies/minor_smr_integral/old_salt.py agree with the targets of the design review."""

import tomllib
from pathlib import Path

import pytest

HERE = Path(__file__).parent.parent / "studies/minor_smr_integral"
EXTRA = ("steam_cut", "fuel_pumps_stop_rods", "half_a_day", "quarter_day")  # remedies, not cases of the targets


@pytest.mark.parametrize("name", ["old_salt", "old_salt_coarse"])
def test_targets_follow_from_the_runs(name):
    found = tomllib.loads((HERE / f"{name}.toml").read_text(encoding="utf-8"))
    for kind in ("nominal", "weak"):
        rows = [r for r in found["run"] if r["weak"] == (kind == "weak") and not any(e in r["case"] for e in EXTRA)]
        assert len(rows) == 10 * 5
        shut = [r["wall_high"] for r in rows if r["case"].endswith("_rods")]
        assert len(shut) == 10
        assert found["targets"][kind] == {
            "O1": max(r["fuel_high"] for r in rows) <= 1033, "O2": max(r["graphite_high"] for r in rows) <= 1003,
            "O3": min(r["fuel_low"] for r in rows) >= 717, "O4": min(r["coolant_low"] for r in rows) >= 668, "O5": max(shut) <= 900}


def test_nothing_runs_away_and_rods_end_every_shutdown_case():
    found = tomllib.loads((HERE / "old_salt.toml").read_text(encoding="utf-8"))["run"]
    assert not any("runs_away_at" in r for r in found)
    rows = [r for r in found if r["case"].endswith("_rods")]
    assert rows and all(r["power_end"] < 1 for r in rows)


def test_the_proposed_rules_meet_all_but_the_wall():
    found = tomllib.loads((HERE / "old_salt.toml").read_text(encoding="utf-8"))["run"]
    rows = [r for r in found if r["case"] in ("coolant_stops_steam_cut_5_s_rods", "fuel_pumps_stop_rods", "feed_of_a_quarter_day")]
    assert len(rows) == 3 * 10
    assert max(r["fuel_high"] for r in rows) <= 1033 and max(r["graphite_high"] for r in rows) <= 1003
    assert min(r["fuel_low"] for r in rows) >= 717 and min(r["coolant_low"] for r in rows) >= 668
