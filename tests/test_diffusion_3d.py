"""Three-dimensional diffusion: analytical box, group coupling and the MSRE against R-Z."""

import numpy as np
import pytest
from scipy.optimize import brentq

from minor.neutronics.diffusion_3d import solve_eigen_3d
from minor.neutronics.msre_3d import solve_msre_3d
from minor.neutronics.msre_rz import load_msre_xs, msre_grid, solve_msre

XS = load_msre_xs()


def test_bare_box_against_the_analytical_solution():
    size, shape = (1.2, 1.6, 2.0), (24, 32, 40)  # x, y, z
    widths = [s / n for s, n in zip(size, shape, strict=True)]
    fill = np.ones(shape[::-1], bool)
    r = solve_eigen_3d(widths, fill, [0.01], [2.0], [[0.0]], [2.4], [1.0], boundary="zero")
    buckling = sum((np.pi / s) ** 2 for s in size)
    assert r.k == pytest.approx(2.4 / (2.0 + 0.01 * buckling), rel=1e-4)


def test_upscatter_between_two_groups():
    # infinite medium (reflective): k from the 2 x 2 balance, with scattering both ways
    fill = np.ones((4, 4, 4), bool)
    removal, scatter = [3.0, 8.0], [[0.0, 2.0], [1.0, 0.0]]
    r = solve_eigen_3d(
        [0.1] * 3, fill, [0.01, 0.005], removal, scatter, [1.0, 12.0], [1.0, 0.0],
        boundary="reflective",
    )
    loss = np.array([[removal[0], -scatter[1][0]], [-scatter[0][1], removal[1]]])
    k = np.array([1.0, 12.0]) @ np.linalg.solve(loss, [1.0, 0.0])
    assert r.k == pytest.approx(k, rel=1e-6)


def test_msre_in_3d_agrees_with_r_z():
    core = solve_msre_3d(XS, 32, 40)
    grid = msre_grid(XS, 39, 59)
    flat = solve_msre(grid, XS)
    assert core.k == pytest.approx(flat.k, rel=0.006)
    assert core.power.shape == (40, 32, 32)
    assert np.average(core.power[core.fill], weights=None) == pytest.approx(1.0)
    # axial power profile, averaged over each level of the vessel
    ring = grid.volumes
    axial_rz = (flat.power * ring).sum(axis=1) / ring.sum(axis=1)
    axial = core.power.sum(axis=(1, 2)) / core.fill.sum(axis=(1, 2))
    z = (np.arange(40) + 0.5) / 40
    assert axial == pytest.approx(np.interp(z, (np.arange(59) + 0.5) / 59, axial_rz), abs=0.08)


@pytest.mark.parametrize(
    "widths, fill, match",
    [([0.1, 0.1, 0.0], np.ones((2, 2, 2), bool), "width"),
     ([0.1] * 3, np.zeros((2, 2, 2), bool), "fill")],
)
def test_bad_geometry_is_rejected(widths, fill, match):
    with pytest.raises(ValueError, match=match):
        solve_eigen_3d(widths, fill, [0.01], [2.0], [[0.0]], [2.4], [1.0])


def test_vacuum_box_against_the_analytical_solution():
    # per direction B tan(B L / 2) = 1 / (2 D), the Marshak condition
    size, shape, d, removal, production = (0.6, 0.6, 0.6), (48, 48, 48), 0.02, 2.0, 2.4
    b = [brentq(lambda x, s=s: x * np.tan(x * s / 2) - 1 / (2 * d), 1e-6, np.pi / s - 1e-9)
         for s in size]
    widths = [s / n for s, n in zip(size, shape, strict=True)]
    r = solve_eigen_3d(widths, np.ones(shape, bool), [d], [removal], [[0.0]], [production], [1.0])
    assert r.k == pytest.approx(production / (removal + d * sum(x**2 for x in b)), rel=3e-4)
