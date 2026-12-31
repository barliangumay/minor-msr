import numpy as np
import pytest

from minor.design import containment as c
from minor.design.coolant_alone import WATER, cool_down, radiated
from minor.design.integral_plant import integral_thermal


@pytest.fixture(scope="module")
def loop():
    return integral_thermal(freezing=True).coolant


def test_energy_is_kept_and_salt_flows_upwards_through_the_coils(loop):
    run = cool_down(loop, lambda t: 3e5, "shell", "steam_generator", 15.0, 787.0, 7200.0)
    assert run["stored"] + run["taken"][-1] == pytest.approx(3e5 * 7200, rel=1e-3)
    assert run["flow"][-1] > 0


def test_long_run_ends_where_the_cooler_takes_the_heat(loop):
    run = cool_down(loop, lambda t: 1.5e5, "shell", "steam_generator", 15.0, 787.0, 5e5)
    assert run["taken"][-1] - run["taken"][-100] == pytest.approx(1.5e5 * (run["time"][-1] - run["time"][-100]), rel=1e-2)
    assert radiated(run["coldest"][-1]) * 15 < 1.5e5 < radiated(run["hottest"][-1]) * 15


def test_nothing_is_radiated_to_water_of_the_same_temperature():
    assert radiated(WATER) == 0
    assert np.all(np.diff(radiated(np.array([400.0, 600.0, 800.0]))) > 0)


def test_boron_trifluoride_of_the_report():
    """ORNL-TM-3866: 252 torr at 621 C."""
    assert c.boron_trifluoride(894.15) == pytest.approx(252 * 133.322, rel=0.02)


def test_vapour_adds_its_pressure_and_never_more_than_at_rest():
    hall = c.Hall(8.6, 12.0, 4.0)
    given = (hall, 34000.0, 866.5, 658.0, 1.3e5, 1507.0, 0.4, 1850.0)
    dry, wet = c.spill(*given, end=3600.0), c.spill(*given, end=3600.0, vapour=c.boron_trifluoride)
    assert dry["vapour_mol"] == 0
    assert dry["peak_pressure"] < wet["peak_pressure"] < dry["peak_pressure"] + c.boron_trifluoride(866.5)
    assert wet["vapour_mol"] >= wet["vapour_mol_after_an_hour"] > 0
