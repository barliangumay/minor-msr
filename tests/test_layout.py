"""A layout of the fuel loop with points, beside the rule of thumb of the circuit study."""

import pytest

from minor.design.layout import fuel_loop, length
from minor.design.reference import load_design
from minor.design.smr import load_limits


@pytest.fixture(scope="module")
def loop():
    return fuel_loop(load_design(), load_limits())


def test_pipes_run_from_the_vessel_through_pump_and_exchanger_and_back(loop):
    design = load_design()
    low, high = (design["layout"]["exchanger_lift"] + sign * design["exchanger"]["tube_length"] / 2 for sign in (-1, 1))
    hot, cold = loop["hot"], loop["cold"]
    assert hot[0][2] > 0 > cold[-1][2]  # out at the top of the vessel, in at the bottom
    assert hot[-1][2] > high and cold[0][2] < low
    assert hot[-1][:2] == cold[0][:2]  # both on the axis of the exchanger
    assert loop["pump"] in hot


def test_each_run_is_along_one_axis(loop):
    for points in (loop["hot"], loop["cold"]):
        for a, b in zip(points, points[1:], strict=False):
            assert sum(abs(x - y) > 1e-9 for x, y in zip(a, b, strict=True)) == 1


def test_length_is_the_sum_of_the_runs(loop):
    assert length([[0, 0, 0], [0, 0, 2], [3, 0, 2]]) == pytest.approx(5.0)
    assert length(loop["hot"]) + length(loop["cold"]) == pytest.approx(11.97 + 8.38, abs=0.02)  # by hand
