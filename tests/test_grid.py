"""X-Y grid and the data of the CNRS benchmark."""

import numpy as np
import pytest

from minor.core.grid import Grid
from minor.data.cnrs import load_cnrs


def test_grid_keeps_x_and_y_apart():
    g = Grid(4, 2, 2.0, 1.0)
    assert (g.shape, g.dx, g.dy) == ((2, 4), 0.5, 0.5)
    assert g.volumes.sum() == pytest.approx(2.0)


@pytest.mark.parametrize("args", [(0, 2, 1.0, 1.0), (2, 2, -1.0, 1.0)])
def test_bad_grid(args):
    with pytest.raises(ValueError):
        Grid(*args)


def test_cnrs_data():
    d = load_cnrs()
    assert d.beta.sum() == pytest.approx(0.0068828, rel=1e-4)
    assert d.chi_prompt.sum() == pytest.approx(1, abs=1e-4)
    assert d.chi_delayed.sum() == pytest.approx(1, abs=1e-4)
    assert d.total[0] == pytest.approx(16.5512)  # m^-1
    assert d.scatter[0, 1] == pytest.approx(5.23316)  # group 1 to group 2
    assert d.scatter[1, 0] == 0  # no upscatter
    assert (d.total - d.scatter.sum(axis=1) > 0).all()  # absorption > 0 in every group


def test_radial_volumes_fill_a_cylinder():
    grid = Grid(7, 5, 0.8, 2.0, radial=True)
    assert grid.volumes.sum() == pytest.approx(np.pi * 0.8**2 * 2.0)
