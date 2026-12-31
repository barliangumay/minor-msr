import math

import numpy as np
import pytest

from minor.design.startup import Point, pull, shape

ONE = Point((0.006,), (0.08,), 3e-4, 0.0, 0.0, 1e30, 1e30, 0.05, 0.0)


def test_the_whole_way_gives_the_whole_worth():
    assert shape(0) == 0 and shape(0.5) == pytest.approx(0.5) and shape(1) == shape(3) == pytest.approx(1)


def test_small_step_grows_with_the_period_of_the_inhour_equation():
    # a rod out in no time, without feedback: exponential growth with the root of the inhour equation
    rho = 0.001
    roots = np.roots([ONE.generation, ONE.beta - rho + ONE.generation * 0.08, -rho * 0.08])
    period = 1 / roots.max()
    one, two = (pull(ONE, rho, 1e-3, 1.0, math.inf, 0, 0, 1, longest=t)["power"] for t in (100.0, 200.0))
    assert two / one == pytest.approx(math.exp(100 / period), rel=1e-3)


def test_feedback_stops_the_rise_and_the_trip_stops_it_earlier():
    core = Point((0.0055,), (0.08,), 3e-4, -3e-5, -1e-5, 8e7, 4e8, 0.06, 1e6)
    free = pull(core, 0.01, 361.0, 273.0, math.inf, 0, 0, 1, longest=300)
    held = pull(core, 0.01, 361.0, 273.0, 5e7, 10.0, 0.03, 13.6)
    assert held["salt_rise"] < free["salt_rise"] < math.inf and held["trip_at"] < 300
