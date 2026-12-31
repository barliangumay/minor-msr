import math

import pytest

from minor.design import containment as c

HALL = c.Hall(8.6, 13.5, 3.0)
SALT = dict(liquidus=658.15, fusion=129700.0, heat_capacity=1506.2, conductivity=0.4, density=1850.0)


def test_volume_of_cylinder_and_cap():
    assert HALL.volume == pytest.approx(math.pi * 8.6**2 * 13.5 + math.pi * 3 / 6 * (3 * 8.6**2 + 9))


def test_drops_warm_the_air_at_constant_volume():
    found = c.spill(HALL, 1000.0, 866.5, drops=1.0 - 1e-9, end=1.0, **SALT)
    air = c.ATMOSPHERE * HALL.volume / c.AIR_R / 313.15
    rise = 1000 * (1506.2 * (866.5 - 313.15) + 129700) / air / c.AIR_CV
    assert found["peak_pressure"] == pytest.approx(c.ATMOSPHERE * rise / 313.15, rel=1e-3)


def test_what_the_salt_loses_is_in_walls_and_air():
    found = c.spill(HALL, 34000.0, 866.5, end=7200.0, **SALT)
    assert found["balance"] == pytest.approx(1.0, abs=0.02)
    assert 313 < found["wall_peak"] < found["floor_peak"] < 866.5


def test_reinforcement_carries_the_pressure():
    round_it, upwards = c.steel_share(150e3, 8.6, 0.8)
    assert round_it * 0.8 * 420e6 * 0.9 == pytest.approx(150e3 * 8.6)
    assert upwards == pytest.approx(round_it / 2)


def test_leak_of_a_room():
    assert c.leaked(1.0, 0.0, 1e-8, 1e4) == pytest.approx(1e-4, rel=1e-3)
    assert c.leaked(1.0, 1e-3, 1e-8, 1e9) == pytest.approx(1e-5, rel=1e-3)
    assert 1e-3 < c.thinning(500.0) < 4e-3
