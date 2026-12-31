"""Steady laminar flow in a cavity with a moving lid."""

import numpy as np
import pytest

from minor.core.grid import Grid
from minor.thermal.cavity_flow import solve_flow


def test_divergence_free():
    g = Grid(32, 24, 2.0, 1.0)
    f = solve_flow(g, 0.025, 0.5)
    assert (f.u.shape, f.v.shape, f.p.shape) == ((24, 33), (25, 32), (24, 32))
    div = np.diff(f.u, axis=1) / g.dx + np.diff(f.v, axis=0) / g.dy
    assert np.abs(div).max() < 1e-8


def test_ghia_re_100_centre():
    f = solve_flow(Grid(64, 64, 1.0, 1.0), 0.01, 1.0)
    u_centre = f.u[31:33, 32].mean()
    assert u_centre == pytest.approx(-0.20581, abs=0.005)  # Ghia et al. 1982


def test_uniform_force_is_held_by_the_pressure():
    g = Grid(8, 8, 1.0, 1.0)
    f = solve_flow(g, 0.01, 0.0, force=(np.full(g.shape, 2.0), np.zeros(g.shape)))
    assert np.abs(f.u).max() < 1e-10
    assert np.diff(f.p, axis=1) == pytest.approx(2.0 * g.dx)


def test_resting_lid_gives_no_flow():
    f = solve_flow(Grid(8, 8, 1.0, 1.0), 0.01, 0.0)
    assert not f.u.any() and not f.v.any()


def test_nonpositive_viscosity_is_rejected():
    with pytest.raises(ValueError, match="viscosity"):
        solve_flow(Grid(8, 8, 1.0, 1.0), 0.0, 1.0)


def test_iteration_limit_raises():
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_flow(Grid(16, 16, 1.0, 1.0), 0.01, 1.0, max_iterations=1)


def test_unequal_cell_sides_give_the_same_cavity_flow():
    f = solve_flow(Grid(64, 40, 1.0, 1.0), 0.01, 1.0)
    u_centre = np.interp(0.5, Grid(64, 40, 1.0, 1.0).y, f.u[:, 32])
    assert u_centre == pytest.approx(-0.20581, abs=0.006)  # Ghia et al. 1982


def test_restart_from_a_converged_flow_takes_one_step():
    g = Grid(16, 16, 1.0, 1.0)
    first = solve_flow(g, 0.01, 1.0)
    again = solve_flow(g, 0.01, 1.0, initial=first)
    assert again.iterations == 1
    assert again.u == pytest.approx(first.u, abs=1e-6)


def test_time_steps_reach_the_steady_flow():
    g = Grid(16, 16, 1.0, 1.0)
    steady = solve_flow(g, 0.01, 1.0)
    flow = solve_flow(g, 0.01, 0.0)
    for _ in range(200):
        flow = solve_flow(g, 0.01, 1.0, initial=flow, dt=1.0)
    assert flow.u == pytest.approx(steady.u, abs=1e-5)


def test_time_step_without_a_start_is_rejected():
    with pytest.raises(ValueError, match="initial"):
        solve_flow(Grid(8, 8, 1.0, 1.0), 0.01, 1.0, dt=1.0)
