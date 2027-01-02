"""The week without power in cells: nothing gets lost, and the older model is a special case."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "studies" / "minor_smr_integral"))
week = pytest.importorskip("week", exc_type=ImportError)

from minor.design import integral, week_alone  # noqa: E402
from minor.design.coolant_alone import opened  # noqa: E402
from minor.design.smr import load_limits  # noqa: E402


@pytest.fixture(scope="module")
def plant():
    return week.plant()


def test_lumped_it_is_the_older_model(plant):
    power = load_limits()["thermal_power"]
    found = week_alone.week(plant, power, days=2.0, longest=30.0, lumped=True)
    older = integral.work_out(integral.load_choices())["loss"]
    assert found["peak"] == pytest.approx(older["peak"], abs=5.0)
    assert found["wall_peak"] == pytest.approx(older["wall_peak"], abs=5.0)
    assert abs(found["balance"]) < 1e-9


def test_a_coolant_loop_that_works_cools_the_graphite_and_no_heat_is_lost(plant):
    power = load_limits()["thermal_power"]
    dead, alive = (week_alone.week(plant, power, 15.0 * n, 0.5 * n, days=0.5, longest=60.0) for n in (0, 1))
    assert alive["graphite"][-1] < dead["graphite"][-1] - 50
    assert alive["water"] > 0 == dead["water"]
    for found in (dead, alive):
        assert abs(found["balance"]) < 1e-9


def test_the_flap_opens_between_its_two_temperatures():
    assert opened(800.0, (880.0, 920.0, 0.05)) == pytest.approx(0.05)
    assert opened(900.0, (880.0, 920.0, 0.05)) == pytest.approx(0.525)
    assert opened(1000.0, (880.0, 920.0, 0.05)) == 1.0


def test_the_file_of_the_design_is_that_of_the_study():
    import tomllib

    study = tomllib.loads((week.HERE / "week.toml").read_text(encoding="utf-8"))
    kept = integral.load_week()
    for name, case in (("plain", "one_loop_fine_cells"), ("fault", "fault_fine_cells")):
        assert kept[name]["peak"] == study[case]["graphite"] <= 1023.15
        assert kept[name]["wall_peak"] == study[case]["wall"] <= 900.0


def test_the_drain_before_day_2_holds_in_every_case():
    import tomllib

    study = tomllib.loads((week.HERE / "drain_day.toml").read_text(encoding="utf-8"))
    older = tomllib.loads((week.HERE / "week.toml").read_text(encoding="utf-8"))
    for loop in ("one_loop", "two_loops"):
        assert study[loop]["expected"] == pytest.approx(older[loop]["fuel_freezes_d"], abs=2e-3)
        assert study[loop]["draws"]["earliest"] == min(study[loop]["draws"]["days"]) >= 3
        assert 2 < study[loop]["all_at_once"] < 3  # the target of 3 days is missed with all doubts at once
        assert study[loop]["draws_films_twice_as_good"]["earliest"] > 2


def test_a_run_can_end_at_the_first_frozen_fuel(plant):
    power = load_limits()["thermal_power"]
    found = week_alone.week(plant, power, 15.0, 0.5, days=1.0, longest=60.0, heat=lambda t: 0.0, until_frozen=True)
    assert found["time"][-1] < 86400 and found["coldest"][-1] < plant.fuel.salt.liquidus <= found["coldest"][-2]
