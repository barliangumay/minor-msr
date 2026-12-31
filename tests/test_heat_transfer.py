import numpy as np
import pytest

from minor.thermal.heat_transfer import bank_colburn, tube_nusselt, wall_resistance


def test_laminar_tube():
    assert tube_nusselt(1000, 10) == pytest.approx(4.36)


def test_turbulent_tube_is_close_to_sieder_tate():
    assert tube_nusselt(2e4, 10) == pytest.approx(0.027 * 2e4**0.8 * 10 ** (1 / 3), rel=0.15)


def test_tube_law_is_continuous_and_rises():
    values = [tube_nusselt(re, 10) for re in np.linspace(2000, 4500, 200)]
    assert np.all(np.diff(values) >= 0)
    assert np.max(np.diff(values)) < 1.0


def test_bank_law_has_no_jump_above_ten_percent():
    for re in (10, 100, 1000):
        assert bank_colburn(re * 0.999, 1.55) == pytest.approx(bank_colburn(re, 1.55), rel=0.1)


@pytest.mark.parametrize("reynolds, esdu", [(1500, 62.1), (6000, 149.7), (30000, 416.0)])
def test_bank_law_agrees_with_esdu(reynolds, esdu):
    """ESDU 73031 for 20 rows, Pr 10, pitch 1.55 tubes, from the Python library `ht`."""
    nusselt = bank_colburn(reynolds, 1.55) * reynolds * 10 ** (1 / 3)
    assert nusselt == pytest.approx(esdu, rel=0.12)


def test_thin_wall_is_a_slab():
    assert wall_resistance(0.01, 0.0098, 20.0) == pytest.approx(0.0001 / 20.0, rel=0.02)


@pytest.mark.parametrize("numbers", [(0, 10), (1000, 0), (-1, 10), (float("nan"), 10)])
def test_impossible_numbers_are_refused(numbers):
    with pytest.raises(ValueError, match="> 0"):
        tube_nusselt(*numbers)
