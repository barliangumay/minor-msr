import pytest

from minor.design.waste import STEFAN, canister


def test_the_wall_gives_off_what_the_salt_makes():
    found = canister(2000.0, 0.5, 300.0, 707.0)
    over = found["wall"] - 300
    taken = 3.14159 * 0.5 * (1.31 * over ** (4 / 3) + 0.7 * STEFAN * (found["wall"] ** 4 - 300**4))
    assert taken == pytest.approx(2000 * 3.14159 * 0.25**2, rel=1e-6)
    assert found["middle"] - found["wall"] == pytest.approx(2000 * 0.25**2 / 4)


def test_no_heat_means_the_temperature_of_the_air():
    found = canister(0.0, 0.5, 300.0, 707.0)
    assert found["wall"] == found["middle"] == pytest.approx(300.0) and found["solid"]


def test_a_wide_canister_melts_in_the_middle():
    assert canister(3000.0, 0.3, 313.0, 707.0)["solid"]
    assert not canister(3000.0, 2.0, 313.0, 707.0)["solid"]


def test_wool_keeps_the_salt_warm():
    bare, thin, thick = (canister(120.0, 0.5, 313.0, 707.0, cover=c)["wall"] for c in (0.0, 0.04, 0.15))
    assert bare < thin < thick
    # a thin layer is a flat one, flux times thickness over conductivity; its larger outside takes back some hundredths of that
    assert canister(120.0, 0.5, 313.0, 707.0, cover=1e-3)["wall"] - bare == pytest.approx(120 * 0.5 / 4 * 1e-3 / 0.05, rel=0.05)
