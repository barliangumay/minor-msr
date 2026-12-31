"""Steady coupling of flow, neutronics, precursors and temperature in the cavity."""

import numpy as np
import pytest

from minor.core.grid import Grid
from minor.coupling.cavity import solve_coupled
from minor.data.cnrs import load_cnrs
from minor.neutronics.diffusion import solve_eigen

DATA = load_cnrs()
GRID = Grid(32, 32, DATA.length, DATA.length)


def static_k():
    beta = DATA.beta.sum()
    return solve_eigen(
        GRID, DATA.diffusion, DATA.total - np.diag(DATA.scatter), DATA.scatter,
        DATA.nu * DATA.fission, (1 - beta) * DATA.chi_prompt + beta * DATA.chi_delayed,
    ).k


def rho(k):
    return (k - 1) / k * 1e5


def test_at_rest_without_feedback_is_the_static_problem():
    r = solve_coupled(GRID, DATA, 1e9, 0.0, feedback=False, buoyancy=False)
    assert r.k == pytest.approx(static_k(), rel=1e-6)


def test_circulation_loses_delayed_neutrons():
    r = solve_coupled(GRID, DATA, 1e9, 0.5, feedback=False, buoyancy=False)
    assert -90 < rho(r.k) - rho(static_k()) < -40


def test_heat_removed_equals_power_and_feedback_is_negative():
    r = solve_coupled(GRID, DATA, 1e9, 0.5, buoyancy=False)
    removed = (1e6 * (r.temperature - 900.0) * GRID.volumes).sum()
    assert removed == pytest.approx(1e9, rel=1e-6)
    assert rho(r.k) - rho(static_k()) < -1000


def test_zero_power_keeps_the_sink_temperature():
    r = solve_coupled(GRID, DATA, 0.0, 0.0)
    assert r.temperature == pytest.approx(900.0)
    assert np.abs(r.flow.u).max() < 1e-10 and np.abs(r.flow.v).max() < 1e-10
    assert not r.fissions.any()


def test_buoyancy_drives_a_symmetric_flow():
    r = solve_coupled(GRID, DATA, 1e9, 0.0)
    assert np.abs(r.flow.v).max() > 0.05
    assert r.flow.v[16] == pytest.approx(r.flow.v[16, ::-1], abs=1e-4)
    assert r.flow.v[16, 16] > 0  # hot salt rises in the middle


def test_negative_power_is_rejected():
    with pytest.raises(ValueError, match="power"):
        solve_coupled(GRID, DATA, -1.0, 0.0)


def test_iteration_limit_raises():
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_coupled(GRID, DATA, 1e9, 0.5, max_iterations=1)
