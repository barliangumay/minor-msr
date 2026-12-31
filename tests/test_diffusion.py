"""Multigroup diffusion eigenvalue against analytical cases."""

import numpy as np
import pytest
from scipy.special import j0

from minor.core.grid import Grid
from minor.neutronics.diffusion import solve_eigen

ONE = ([0.01], [2.0], [[0.0]], [2.2], [1.0])


def test_bare_square_with_zero_flux_matches_buckling():
    k = solve_eigen(Grid(80, 80, 2.0, 2.0), *ONE, "zero").k
    assert k == pytest.approx(2.2 / (2.0 + 0.01 * 2 * (np.pi / 2.0) ** 2), rel=1e-5)


def test_two_groups_reflective_gives_infinite_medium():
    k = solve_eigen(
        Grid(4, 6, 1.0, 2.0),
        [1.0, 0.5], [3.0, 8.0], [[0, 2.0], [0, 0]], [0.5, 12.0], [1.0, 0.0],
        "reflective",
    ).k
    assert k == pytest.approx((0.5 + 12.0 * 2.0 / 8.0) / 3.0, rel=1e-8)


def test_upscatter_reaches_the_infinite_medium_value():
    removal, scatter = np.array([3.0, 8.0]), np.array([[0.0, 2.0], [4.0, 0.0]])
    production, chi = np.array([0.5, 12.0]), np.array([1.0, 0.0])
    matrix = np.linalg.solve(np.diag(removal) - scatter.T, np.outer(chi, production))
    k = solve_eigen(Grid(3, 3, 1.0, 1.0), [1.0, 0.5], removal, scatter, production, chi,
                    "reflective").k
    assert k == pytest.approx(max(np.linalg.eigvals(matrix).real), rel=1e-7)


def test_vacuum_leaks_less_than_zero_flux():
    grid = Grid(20, 20, 2.0, 2.0)
    zero, vacuum, closed = (solve_eigen(grid, *ONE, b).k for b in ("zero", "vacuum", "reflective"))
    assert zero < vacuum < closed


def test_flux_is_normalised_to_unit_production():
    grid = Grid(10, 6, 2.0, 1.0)
    result = solve_eigen(grid, *ONE)
    assert result.flux.shape == (1, 6, 10)
    assert (2.2 * result.flux * grid.volumes).sum() == pytest.approx(1.0)


def test_nonpositive_diffusion_is_rejected():
    with pytest.raises(ValueError, match="diffusion"):
        solve_eigen(Grid(4, 4, 1.0, 1.0), [0.0], *ONE[1:])


def test_unknown_boundary_is_rejected():
    with pytest.raises(ValueError, match="boundary"):
        solve_eigen(Grid(4, 4, 1.0, 1.0), *ONE, "open")


def test_iteration_limit_raises():
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_eigen(Grid(8, 8, 1.0, 1.0), *ONE, max_iterations=1)


def test_strong_upscatter_is_solved_exactly():
    # groups 2 and 3 exchange almost all their neutrons: sweeping group by group barely converges
    k = solve_eigen(
        Grid(20, 20, 2.0, 2.0), [0.01] * 3, [5.0, 30.003, 30.003],
        [[0, 5.0, 0], [0, 0, 30.0], [0, 30.0, 0]], [0.0, 0.0033, 0.0033], [1.0, 0.0, 0.0],
        "reflective",
    ).k
    assert k == pytest.approx(1.1, rel=1e-7)


def test_bare_rectangle_keeps_the_two_steps_apart():
    k = solve_eigen(Grid(20, 80, 1.0, 3.0), *ONE, "zero").k
    buckling = (np.pi / 1.0) ** 2 + (np.pi / 3.0) ** 2
    assert k == pytest.approx(2.2 / (2.0 + 0.01 * buckling), rel=2e-4)


def test_emission_replaces_the_fission_spectrum():
    grid = Grid(12, 12, 1.0, 1.0)
    args = ([1.0, 0.5], [3.0, 8.0], [[0, 2.0], [0, 0]], [0.5, 12.0], [0.8, 0.2])
    plain = solve_eigen(grid, *args)
    chi = np.array([0.8, 0.2])[:, None, None]
    again = solve_eigen(grid, *args, emission=lambda f: chi * f, flux=plain.flux)
    assert again.k == pytest.approx(plain.k, rel=1e-7)
    assert again.iterations < plain.iterations


def test_bare_cylinder_against_the_bessel_solution():
    # one group, zero flux outside: B^2 = (2.405 / R)^2 + (pi / H)^2
    radius, height, d, removal, production = 0.7, 1.6, 0.01, 2.0, 2.4
    grid = Grid(70, 80, radius, height, radial=True)
    result = solve_eigen(grid, [d], [removal], [[0.0]], [production], [1.0], boundary="zero")
    buckling = (2.404825557695773 / radius) ** 2 + (np.pi / height) ** 2
    assert result.k == pytest.approx(production / (removal + d * buckling), rel=1e-4)
    shape = j0(2.404825557695773 * grid.x / radius)
    middle = result.flux[0, grid.ny // 2]
    assert middle / middle[0] == pytest.approx(shape / shape[0], abs=2e-3)
