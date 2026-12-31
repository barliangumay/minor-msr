import math

import numpy as np
import pytest

from minor.components.pump import FLAT, Pump, load_pump


def test_curve_follows_the_measured_points_of_the_msre_pump():
    pump, points = load_pump("msre_fuel")
    assert len(points) == 13
    for speed, flow, head in points:
        assert pump.head(speed, flow) == pytest.approx(head, abs=0.03)
    assert pump.head(1.0, 1.0) == pytest.approx(1, abs=0.02)
    heads = [pump.head(1.0, q) for q in np.linspace(0.8, 1.3, 11)]
    assert all(np.diff(heads) < 0)


def test_a_pump_at_rest_only_resists():
    pump, _ = load_pump("msre_fuel")
    assert pump.head(0.0, 0.5) < 0 < pump.head(0.0, -0.5)
    assert pump.head(0.0, 0.0) == 0


def test_flat_curve_is_the_speed_squared():
    assert Pump(FLAT).head(0.5, 0.9) == 0.25


def test_coastdown_is_exact_and_ends_at_rest():
    pump = Pump(FLAT, coast_time=5.0, friction=0.3)
    root = math.sqrt(0.3)
    stop = 5 / root * math.atan(1 / root)
    assert pump.stops_after == pytest.approx(stop)
    speed = 1.0
    for _ in range(40):
        speed = pump.coast(speed, 0.1)
    assert speed == pytest.approx(root * math.tan(math.atan(1 / root) - root * 4 / 5))
    assert pump.coast(1.0, stop + 1) == 0
    assert Pump(FLAT, coast_time=5.0).coast(1.0, 5.0) == pytest.approx(0.5)


def test_bad_values_are_refused():
    with pytest.raises(ValueError, match="coast_time"):
        Pump(FLAT, coast_time=0)
    with pytest.raises(ValueError, match="friction"):
        Pump(FLAT, friction=-1)
    with pytest.raises(ValueError, match="resist"):
        Pump((1.0, 0.0, 0.5))
