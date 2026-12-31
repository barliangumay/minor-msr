"""SP3 against the transport solutions of LA-13511 (one group, bare Pu-239)."""

import numpy as np
import pytest

from minor.core.grid import Grid
from minor.neutronics.diffusion import solve_eigen

TOTAL, SCATTER, FISSION, CAPTURE = 0.32640, 0.225216, 0.081600, 0.019584  # 1/cm, table 5
NU = {1.5: 3.24, 1.4: 2.84}
LONG = 1e6  # cm, a side that does not leak


def k(grid, c, order, boundary="vacuum"):
    return solve_eigen(grid, [1 / (3 * TOTAL)], [FISSION + CAPTURE], [[0.0]], [NU[c] * FISSION], [1.0],
                       boundary=boundary, tolerance=1e-10, sp3=order == 3).k


@pytest.mark.parametrize(("c", "infinite"), [(1.5, 2.612903), (1.4, 2.290323)])
def test_infinite_medium(c, infinite):
    for order in (1, 3):
        assert k(Grid(3, 3, 5.0, 5.0), c, order, "reflective") == pytest.approx(infinite, rel=1e-6)


@pytest.mark.parametrize(("c", "a", "p3"), [(1.5, 1.853722, 0.9715), (1.4, 2.256751, 0.9805)])
def test_sp3_of_a_slab_is_p3(c, a, p3):
    """In a slab SP3 is P3; `p3` was solved apart, with cosines, from the moment equations."""
    assert k(Grid(400, 1, 2 * a, LONG), c, 3) == pytest.approx(p3, abs=5e-4)


@pytest.mark.parametrize(("c", "grid", "diffusion", "sp3"), [
    (1.5, lambda n: Grid(n, 1, 2 * 1.853722, LONG), 0.8642, 0.9717),
    (1.4, lambda n: Grid(n, 1, 2 * 2.256751, LONG), 0.8891, 0.9807),
    (1.4, lambda n: Grid(n, 1, 4.279960, LONG, radial=True), 0.9349, 1.0332),
], ids=["slab 1.5", "slab 1.4", "cylinder 1.4"])
def test_bare_bodies_at_their_critical_size(c, grid, diffusion, sp3):
    """Recorded values, k = 1 in transport theory. The plan asked SP3 for half the error of diffusion
    and, for the slab of c = 1.4, for 1 %: the cylinder (3.3 against 6.5 %) and that 1 % (1.9 %) are
    missed. Bodies of one to three mean free paths are the hardest case for both."""
    assert k(grid(400), c, 1) == pytest.approx(diffusion, abs=5e-4)
    assert k(grid(400), c, 3) == pytest.approx(sp3, abs=5e-4)


def test_the_zeroth_moment_is_returned_and_stays_positive():
    grid = Grid(50, 1, 2 * 2.256751, LONG)
    out = solve_eigen(grid, [1 / (3 * TOTAL)], [FISSION + CAPTURE], [[0.0]], [NU[1.4] * FISSION], [1.0], sp3=True)
    assert out.flux.shape == (1, 1, 50)
    assert np.all(out.flux > 0)
    assert (NU[1.4] * FISSION * out.flux * grid.volumes).sum() == pytest.approx(1.0)


def test_upscatter_in_sp3_reaches_the_infinite_medium_value():
    grid = Grid(3, 3, 5.0, 5.0)
    args = ([1.0, 0.5], [0.3, 0.4], [[0.0, 0.2], [0.1, 0.0]], [0.05, 0.6], [1.0, 0.0])
    for order in (False, True):
        out = solve_eigen(grid, *args, boundary="reflective", tolerance=1e-10, sp3=order)
        flux = np.linalg.solve(np.array([[0.3, -0.1], [-0.2, 0.4]]), [1.0, 0.0])
        assert out.k == pytest.approx(np.dot([0.05, 0.6], flux), rel=1e-8)
