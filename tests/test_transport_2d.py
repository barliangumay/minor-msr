"""Steady transport of a scalar by a given flow."""

import numpy as np
import pytest

from minor.core.grid import Grid
from minor.thermal.cavity_flow import solve_flow
from minor.thermal.transport_2d import Transport, solve_transport


def test_uniform_source_without_flow():
    g = Grid(10, 6, 2.0, 1.0)
    c = solve_transport(g, np.zeros((6, 11)), np.zeros((7, 10)), 1e-3, 0.5, np.full(g.shape, 3.0))
    assert np.allclose(c, 6.0)


def test_flow_only_moves_what_the_sink_balances():
    g = Grid(32, 32, 2.0, 2.0)
    f = solve_flow(g, 0.025, 0.5)
    source = np.zeros(g.shape)
    source[8:16, 8:16] = 1.0
    c = solve_transport(g, f.u, f.v, 1e-7, 0.2, source)
    assert (0.2 * c * g.volumes).sum() == pytest.approx((source * g.volumes).sum(), rel=1e-8)
    assert c.min() >= -1e-12


def test_diffusion_across_the_cavity_matches_the_cosine_mode():
    g = Grid(80, 4, 1.0, 1.0)
    mode = np.cos(np.pi * g.x)
    c = solve_transport(g, np.zeros((4, 81)), np.zeros((5, 80)), 0.1, 1.0,
                        np.tile(mode, (4, 1)))
    assert c[0] == pytest.approx(mode / (1.0 + 0.1 * np.pi**2), abs=1e-3)


@pytest.mark.parametrize("diffusivity, sink", [(1e-3, 0.0), (0.0, 1.0), (1e-3, -1.0)])
def test_bad_coefficients_are_rejected(diffusivity, sink):
    g = Grid(4, 4, 1.0, 1.0)
    with pytest.raises(ValueError):
        solve_transport(g, np.zeros((4, 5)), np.zeros((5, 4)), diffusivity, sink, np.ones((4, 4)))


def test_wrong_velocity_shape_is_rejected():
    g = Grid(4, 3, 1.0, 1.0)
    with pytest.raises(ValueError, match="shape"):
        solve_transport(g, np.zeros((3, 4)), np.zeros((4, 4)), 1e-3, 1.0, np.ones(g.shape))


def _swirl_error(cells, rows=None):
    """Largest error for c = cos(pi x) cos(pi y) carried round by a swirl with closed walls."""
    g = Grid(cells, rows or cells, 1.0, 1.0)
    psi = 0.2 * np.outer(
        np.sin(np.pi * np.arange(g.ny + 1) * g.dy), np.sin(np.pi * np.arange(g.nx + 1) * g.dx)
    )
    u, v = np.diff(psi, axis=0) / g.dy, -np.diff(psi, axis=1) / g.dx
    x, y = np.meshgrid(g.x, g.y)
    exact = np.cos(np.pi * x) * np.cos(np.pi * y)
    speed_x = 0.2 * np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
    speed_y = -0.2 * np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    source = (
        -speed_x * np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
        - speed_y * np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
        + (1e-3 * 2 * np.pi**2 + 1.0) * exact
    )
    c = solve_transport(g, u, v, 1e-3, 1.0, source)
    return np.abs(c - exact).mean()


def test_convection_is_second_order_accurate():
    assert _swirl_error(32) / _swirl_error(64) > 3.0


def test_convection_stays_second_order_with_unequal_cell_sides():
    assert _swirl_error(32, 48) / _swirl_error(64, 96) > 3.0


def test_diffusion_along_y_matches_the_cosine_mode():
    g = Grid(4, 80, 1.0, 2.0)
    mode = np.cos(np.pi * g.y / 2.0)
    c = solve_transport(g, np.zeros((80, 5)), np.zeros((81, 4)), 0.1, 1.0,
                        np.tile(mode[:, None], (1, 4)))
    assert c[:, 0] == pytest.approx(mode / (1.0 + 0.1 * (np.pi / 2.0) ** 2), abs=1e-3)


def test_nearly_zero_sink_raises_instead_of_returning_nonsense():
    g = Grid(8, 8, 1.0, 1.0)
    with pytest.raises(ValueError, match="balance"):
        solve_transport(g, np.zeros((8, 9)), np.zeros((9, 8)), 1e-3, 1e-18, np.ones(g.shape))


def test_factorised_transport_is_reused():
    g = Grid(16, 12, 2.0, 1.0)
    f = solve_flow(g, 0.025, 0.5)
    transport = Transport(g, f.u, f.v, 1e-3, 0.3)
    source = np.outer(np.arange(12), np.arange(16)) / 100
    first = transport.solve(source)
    assert first == pytest.approx(solve_transport(g, f.u, f.v, 1e-3, 0.3, source))
    assert transport.solve(2 * source, guess=2 * first) == pytest.approx(2 * first, rel=1e-6)


def test_repeated_single_sweeps_reach_the_full_solution():
    g = Grid(24, 24, 2.0, 2.0)
    f = solve_flow(g, 0.025, 0.5)
    transport = Transport(g, f.u, f.v, 1e-7, 0.3)
    source = np.zeros(g.shape)
    source[6:12, 6:12] = 1.0
    c = None
    for _ in range(200):
        c = transport.solve(source, c, sweeps=1)
    assert c == pytest.approx(transport.solve(source), abs=1e-6)


def test_radial_grid_conserves_the_scalar():
    # a ring vortex in the R-Z plane, from a stream function so it has no divergence
    grid = Grid(20, 30, 1.0, 2.0, radial=True)
    r, z = np.arange(21) * grid.dx, np.arange(31) * grid.dy
    psi = 0.1 * np.outer(np.sin(np.pi * z / 2.0), r**2 * (1 - r**2))
    v = np.diff(psi, axis=1) / (np.pi * np.diff(r**2))
    u = np.zeros((30, 21))
    u[:, 1:] = -np.diff(psi, axis=0)[:, 1:] / (2 * np.pi * r[1:] * grid.dy)
    assert np.abs(u).max() > 0.005 and np.abs(v).max() > 0.005
    source = np.zeros(grid.shape)
    source[:, :5] = 1.0
    c = solve_transport(grid, u, v, 0.005, 0.5, source)
    assert (0.5 * c * grid.volumes).sum() == pytest.approx((source * grid.volumes).sum(), rel=1e-10)
    assert c.min() >= -1e-12
    uniform = solve_transport(grid, u, v, 0.005, 0.5, 1.0)
    assert uniform == pytest.approx(2.0)
