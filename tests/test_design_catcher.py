import math
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from minor.design.catcher import CURIE, GasLoop, steel_permeability
from minor.design.integral import load_operation
from minor.design.tritium import DAY

LOOP = GasLoop(500.0, 400.0, 400.0, 1e4, 1.5e-3, 440.0, 315.0, 0.1, 0.99, 0.01)


def test_permeability_of_the_table():
    # 1.2e-4 mol/(m s MPa^(1/2)) and 59.8 kJ/mol: by hand at 500 K
    assert steel_permeability(500.0) == pytest.approx(1.2e-7 * math.exp(-14.385), rel=1e-3)


@pytest.mark.parametrize("hydrogen", [0.0, 1e-5])
def test_what_comes_in_goes_out(hydrogen):
    found = replace(LOOP, hydrogen=hydrogen).steady()
    assert found["caught"] + found["plates"] + found["leaks"] == pytest.approx(500.0, rel=1e-9)
    assert found["leaks"] == pytest.approx(0.01 * found["held"], rel=1e-9)


def test_plates_follow_the_root_of_the_pressure_and_hydrogen_makes_it_a_line():
    assert LOOP.flows(4e-9)["plates"] == pytest.approx(2 * LOOP.flows(1e-9)["plates"], rel=1e-9)
    swamped = replace(LOOP, hydrogen=1e-4)
    assert swamped.flows(4e-9)["plates"] == pytest.approx(4 * swamped.flows(1e-9)["plates"], rel=1e-3)
    assert swamped.flows(1e-9)["plates"] < 0.01 * LOOP.flows(1e-9)["plates"]


def test_even_plates_by_hand():
    even = replace(LOOP, hot=400.0, cold=400.0)
    by_hand = steel_permeability(400.0) * 1e4 / 1.5e-3 * math.sqrt(101325 * 1e-9) * DAY / CURIE
    assert even.flows(1e-9)["plates"] == pytest.approx(by_hand, rel=1e-6)


def test_a_day_without_the_catcher_keeps_the_balance():
    before, after = LOOP.steady()["held"], LOOP.stopped()
    assert after["held"] - before + after["released"] == pytest.approx(500.0, rel=1e-6)
    assert after["released"] == pytest.approx(LOOP.stopped(steps=8000)["released"], rel=1e-3)


def test_the_study_says_what_the_review_says():
    study = tomllib.loads((Path(__file__).parent.parent / "studies/minor_smr_integral/catcher.toml").read_text(encoding="utf-8"))
    assert not study["first"]["N1"] and not study["first"]["N2"] and not study["first"]["N4"]
    assert all(study["second"][k] for k in ("N1", "N2", "N3", "N4"))


def test_one_rod_in_operation_stays_under_what_the_study_allows():
    study = tomllib.loads((Path(__file__).parent.parent / "studies/minor_smr_integral/rods.toml").read_text(encoding="utf-8"))
    assert load_operation()["single_rod_worth"] <= min(study["allowed_in_operation"].values())  # weak feedback included
