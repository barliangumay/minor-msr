"""Creep, thermal stress and transients of the vessel wall."""

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.design import creep

MODULUS, EXPANSION = 180e9, 1.5e-5


def test_allowable_stress_is_that_of_the_code():
    for fahrenheit, psi in ((1100, 13000), (1300, 3500)):
        assert creep.allowable((fahrenheit + 459.67) / 1.8) == pytest.approx(psi * creep.PSI, rel=1e-6)
    assert creep.allowable(839.0) > 4 * creep.allowable(977.0)


def test_creep_law_goes_through_the_tests():
    law = creep.creep_law()
    assert 4 < law.power < 6 and 3e5 < law.heat < 4.5e5 and math.exp(law.scatter) < 1.6
    # test 1840: 27 500 psi at 704 C, 3.5e-4 per hour, 347 h to rupture
    assert law.rate(27500 * creep.PSI, 977.15) * 3600 == pytest.approx(3.5e-4, rel=1.0)
    assert 347 / 5 < law.hours(27500 * creep.PSI, 977.15) < 347 * 5


def test_thermal_stress_of_a_plate_that_cannot_bend():
    wall = creep.profile(840.0, 0.05, 10000.0, 0.0, 20.0, layers=200)
    assert wall[0] - wall[-1] == pytest.approx(10000 * 0.05 / 20, rel=0.01)
    thermal = EXPANSION * (wall - wall.mean())
    stress = creep._stress(np.vstack([thermal, thermal]), np.zeros(2), MODULUS)
    assert abs(stress).max() == pytest.approx(MODULUS * EXPANSION * 25 / 2 / 0.7, rel=0.01)
    assert np.allclose(stress.mean(axis=1), 0, atol=1)


def test_a_heated_wall_gets_all_its_heat_out():
    # insulated outside, heat made inside: the outside is hotter by q s^2 / 2 k
    wall = creep.profile(840.0, 0.05, 0.0, 1e5, 20.0, layers=400)
    assert wall[-1] - 840.0 == pytest.approx(1e5 * 0.05**2 / 2 / 20, rel=0.01)


def test_thermal_stress_relaxes_as_a_bar_held_at_its_ends():
    """Two equal halves of opposite stress: d sigma/dt = -E/(1 - nu) A sigma^n / 2, with the solution of a power law."""
    law = creep.CreepLaw(1e-48, 5.0, 0.0, 0.0, (4e4, 0.0, 0.0), 0.0)
    grid = np.array([800.0, 840.0])
    first = MODULUS * EXPANSION * 20 / 0.7
    seconds = 1e5
    expected = (first**-4 + 4 * MODULUS / 0.7 * 1e-48 / 2 * seconds) ** -0.25
    found = creep.live(grid, (0.0, 0.0), MODULUS, EXPANSION, law, seconds)
    assert found["stress_start"] == pytest.approx(first)
    assert 0.3 * first < expected < 0.9 * first
    assert found["stress_end"] == pytest.approx(expected, rel=0.02)


def test_slow_change_of_the_salt_makes_no_stress_and_a_fast_one_the_full():
    grid = np.full(20, 840.0)
    def run(salt, film):
        return creep.shock(grid, salt, film, 0.05, 0.0, 20.0, 5e6, MODULUS, EXPANSION, (0.0, 0.0), 2000.0)["range"]
    slow, fast = run(lambda t: 840 - 0.001 * t, 5000.0), run(lambda t: 740.0, 1e6)
    full = MODULUS * EXPANSION * 100 / 0.7
    assert slow < 0.01 * full and 0.7 * full < fast < full


def test_the_wall_of_the_design_lasts():
    found = tomllib.loads((Path(__file__).parent.parent / "studies/minor_smr_integral/vessel_wall.toml").read_text(encoding="utf-8"))
    assert all(found["results"][f"K{n}"] for n in range(1, 7))
    assert not found["results"]["steam_lost_held"] and found["results"]["steam_lost_rods_30_s_held"]


def test_the_wall_holds_with_the_shutdown_that_the_design_asks_for():
    import tomllib
    from pathlib import Path

    from minor.design.integral import load_operation

    path = Path(__file__).parent.parent / "studies/minor_smr_integral/vessel_wall.toml"
    study = tomllib.loads(path.read_text(encoding="utf-8"))
    case = study[f"steam_lost_rods_{load_operation()['steam_loss_shutdown_delay']:g}_s"]
    assert case["range_60_mm"] < case["limit"]
    assert study["steam_lost"]["range_60_mm"] > study["steam_lost"]["limit"]  # without rods it does not


def test_the_wall_holds_when_the_coolant_pumps_stop_and_the_rods_go_in():
    path = Path(__file__).parent.parent / "studies/minor_smr_integral/vessel_wall.toml"
    case = tomllib.loads(path.read_text(encoding="utf-8"))["coolant_lost_rods_30_s"]
    assert case["range_60_mm"] < case["limit"]
