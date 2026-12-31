"""Time-dependent cavity: spatial kinetics with moving precursors, flow and temperature."""

import numpy as np
import pytest

from minor.core.grid import Grid
from minor.coupling.cavity import solve_coupled
from minor.coupling.cavity_transient import frequency_response, march
from minor.data.cnrs import load_cnrs

DATA = load_cnrs()
GRID = Grid(16, 16, DATA.length, DATA.length)


@pytest.fixture(scope="module")
def start():
    return solve_coupled(GRID, DATA, 1e9, 0.5, tolerance=1e-9)


def test_without_a_perturbation_the_power_stays(start):
    power = march(GRID, DATA, start, lambda t: 1e6, 0.5, 20)
    assert power == pytest.approx(1e9, rel=1e-6)


def test_a_step_in_cooling_ends_at_the_new_steady_power(start):
    # more cooling at the same temperature field needs more power
    power = march(GRID, DATA, start, lambda t: 1.1e6, 1.0, 300)
    assert power[-1] > 1.05e9
    assert power[-1] == pytest.approx(power[-20], rel=1e-3)


def test_faster_cooling_waves_move_the_power_less_and_later(start):
    slow = frequency_response(GRID, DATA, start, 0.025, steps_per_period=40)
    fast = frequency_response(GRID, DATA, start, 0.4, steps_per_period=40)
    assert 1 > slow[0] > fast[0] > 0
    assert 0 > slow[1] > fast[1] > -120


@pytest.mark.parametrize("dt, steps", [(0.0, 3), (-1.0, 3), (0.1, 0)])
def test_bad_time_steps_are_rejected(start, dt, steps):
    with pytest.raises(ValueError):
        march(GRID, DATA, start, lambda t: 1e6, dt, steps)


def test_the_time_step_is_second_order(start):
    # implicit Euler lags by some 180/steps degrees; the answer must not need hundreds of steps
    coarse = frequency_response(GRID, DATA, start, 0.4, steps_per_period=50)
    fine = frequency_response(GRID, DATA, start, 0.4, steps_per_period=200)
    assert coarse[0] == pytest.approx(fine[0], rel=0.015)
    assert coarse[1] == pytest.approx(fine[1], abs=0.5)


def test_gain_is_the_peak_above_the_mean_as_the_paper_defines_it(start):
    # Tiberga et al. (2020), step 2.1: (Pmax - Pavg) / Pavg over the relative amplitude of gamma
    frequency, n, periods = 0.05, 50, 3
    omega = 2 * np.pi * frequency
    power = march(
        GRID, DATA, start, lambda t: 1e6 * (1 + 0.1 * np.sin(omega * t)),
        1 / (frequency * n), periods * n,
    )[-n:]
    gain, _ = frequency_response(GRID, DATA, start, frequency, n, periods=periods)
    assert gain == pytest.approx((power.max() - power.mean()) / power.mean() / 0.1, rel=1e-4)


@pytest.mark.parametrize("off", [{"feedback": False, "buoyancy": False}, {"buoyancy": False}])
def test_a_start_without_the_full_coupling_is_rejected(off):
    partial = solve_coupled(GRID, DATA, 1e9, 0.5, **off)
    with pytest.raises(ValueError, match="coupled"):
        march(GRID, DATA, partial, lambda t: 1e6, 0.5, 2)


def test_no_power_has_no_frequency_response():
    cold = solve_coupled(GRID, DATA, 0.0, 0.5)
    with pytest.raises(ValueError, match="power"):
        frequency_response(GRID, DATA, cold, 0.1, steps_per_period=10, periods=1)
