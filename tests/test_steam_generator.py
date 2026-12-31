import math

import pytest

from minor.data.salt import load_salt
from minor.design.steam_generator import SteamGenerator, size

PART = SteamGenerator(400, 0.0127, 0.002, 0.0222, 0.46, 1.2, 19.0)


def water(kelvin, h):
    """A liquid with constant properties, so that the result can be checked by hand."""
    t = kelvin if h is None else h / 5000.0
    return {"h": 5000.0 * t, "t": t, "rho": 700.0, "mu": 1e-4, "k": 0.5, "cp": 5000.0}


def test_heat_balance_and_area():
    salt = load_salt("nabf4_naf_coolant")
    found = size(PART, salt, 500.0, 860.0, water, 640.0, 800.0, 25e6, 710.0)
    assert found["heat"] == pytest.approx(500 * salt.heat_capacity(785.0) * 150)
    assert found["water_flow"] == pytest.approx(found["heat"] / 5000 / 160)
    assert found["area"] == pytest.approx(400 * math.pi * 0.0127 * found["length"])
    # over 60 to 70 K of difference; the metal alone lets through k / (r ln(ro/ri)) = 7900 W/(m2 K)
    metal = 19.0 / (0.00635 * math.log(0.0127 / 0.0087))
    assert found["area"] > found["heat"] / metal / 70
    assert 640 < found["coldest_salt_wall"] < 710


def test_free_volume():
    assert PART.salt_volume(10.0) == pytest.approx(10 * math.pi / 4 * (0.46**2 - 400 * 0.0127**2))
