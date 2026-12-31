"""Moving precursors in X-Y-Z: transport, mirror faces and the extruded CNRS cavity."""

import numpy as np
import pytest

from minor.core.grid import Grid
from minor.coupling.cavity import solve_coupled
from minor.coupling.cavity_transient import march
from minor.coupling.cavity_transient_3d import march_3d
from minor.data.cnrs import load_cnrs
from minor.neutronics.diffusion_3d import solve_eigen_3d
from minor.thermal.transport_2d import solve_transport
from minor.thermal.transport_3d import solve_transport_3d

DATA = load_cnrs()


def _vortex(grid):
    """Face velocities of one closed eddy, free of divergence: from a stream function at corners."""
    x = np.linspace(0, 1, grid.nx + 1)
    y = np.linspace(0, 1, grid.ny + 1)
    stream = 0.1 * np.outer(np.sin(np.pi * y), np.sin(np.pi * x))
    return np.diff(stream, axis=0) / grid.dy, -np.diff(stream, axis=1) / grid.dx


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
def test_transport_in_each_plane_matches_the_2d_solver(plane):
    grid = Grid(8, 10, 1.0, 1.0)
    u, v = _vortex(grid)
    source = np.zeros(grid.shape)
    source[2:5, 1:4] = 1.0
    flat = solve_transport(grid, u, v, 0.01, 0.3, source)
    # the plane of the 2D case is laid along two of the axes, repeated three times along the third
    axis = {"xy": 0, "xz": 1, "yz": 2}[plane]

    def lay(field):
        return np.repeat(np.expand_dims(field, axis), 3, axis=axis)

    shape = lay(source).shape
    faces = [np.zeros((shape[0], shape[1], shape[2] + 1)),
             np.zeros((shape[0], shape[1] + 1, shape[2])),
             np.zeros((shape[0] + 1, shape[1], shape[2]))]
    first, second = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[plane]
    faces[first], faces[second] = lay(u), lay(v)
    widths = [0.2, 0.2, 0.2]
    for where, step in zip((first, second), (grid.dx, grid.dy), strict=True):
        widths[where] = step
    found = solve_transport_3d(widths, *faces, 0.01, 0.3, lay(source))
    np.testing.assert_allclose(found, lay(flat), rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_mirror_faces_on_one_pair_leave_a_slab_of_the_other_two(axis):
    shape, size = [12, 12, 12], [1.0, 1.0, 1.0]
    boundary = ["zero", "zero", "zero"]
    boundary[axis] = "reflective"
    widths = [s / n for s, n in zip(size, shape, strict=True)]
    core = solve_eigen_3d(widths, np.ones(shape, bool), [0.01], [2.0], [[0.0]], [2.4], [1.0],
                          boundary=tuple(boundary))
    assert core.k == pytest.approx(2.4 / (2.0 + 0.01 * 2 * np.pi**2), rel=2e-3)


@pytest.fixture(scope="module")
def start():
    grid = Grid(12, 12, DATA.length, DATA.length)
    return grid, solve_coupled(grid, DATA, 1e9, 0.5, tolerance=1e-9)


def test_the_extruded_steady_state_stays(start):
    grid, state = start
    power = march_3d(grid, DATA, state, lambda t: 1e6, 0.5, 10, layers=3)
    assert power == pytest.approx(1e9, rel=1e-6)


def test_the_extruded_cavity_follows_the_2d_march(start):
    grid, state = start

    def gamma(t):
        return 1e6 * (1 + 0.1 * np.sin(2 * np.pi * 0.1 * t))

    flat = march(grid, DATA, state, gamma, 0.25, 24)
    deep = march_3d(grid, DATA, state, gamma, 0.25, 24, layers=3)
    np.testing.assert_allclose(deep, flat, rtol=2e-6)


@pytest.mark.parametrize("layers, depth", [(0, 1.0), (2, 0.0)])
def test_a_3d_march_needs_layers_and_depth(start, layers, depth):
    grid, state = start
    with pytest.raises(ValueError, match="layers"):
        march_3d(grid, DATA, state, lambda t: 1e6, 0.5, 2, layers=layers, depth=depth)
