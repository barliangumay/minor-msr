"""The OpenFOAM adapter. The parser is tested everywhere, the solver where Docker has the image."""

import shutil
import subprocess

import numpy as np
import pytest

from minor.adapters.openfoam_flow import IMAGE, _read, openfoam
from minor.core.grid import Grid
from minor.thermal.cavity_flow import solve_flow

HEADER = "FoamFile { class volVectorField; }\n"


@pytest.mark.parametrize(
    "body, expected",
    [
        ("internalField uniform 0;", [0.0]),
        ("internalField uniform (1 2 0);", [[1.0, 2.0, 0.0]]),
        ("internalField nonuniform List<scalar> \n2\n(\n3\n4\n)\n;", [3.0, 4.0]),
        ("internalField nonuniform List<vector> \n2\n(\n(1 0 0)\n(0 2 0)\n)\n;",
         [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
    ],
)
def test_fields_are_read(tmp_path, body, expected):
    path = tmp_path / "U"
    path.write_text(HEADER + body)
    assert _read(path) == pytest.approx(np.array(expected))


def _image_present() -> bool:
    if shutil.which("docker") is None:
        return False
    found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    return found.returncode == 0


needs_image = pytest.mark.skipif(not _image_present(), reason="needs Docker with the image")


@needs_image
def test_openfoam_agrees_with_the_internal_solver_and_handles_rest():
    grid = Grid(16, 16, 2.0, 2.0)
    with openfoam() as foam:
        rest = foam(grid, 0.025, 0.0)
        assert np.abs(rest.u).max() < 1e-12 and np.abs(rest.p).max() < 1e-12
        theirs, ours = foam(grid, 0.025, 0.5), solve_flow(grid, 0.025, 0.5)
        middle = np.s_[2:-2, 2:-2]
        assert np.abs(theirs.u - ours.u)[middle].max() < 0.02
        divergence = np.diff(theirs.u, axis=1) / grid.dx + np.diff(theirs.v, axis=0) / grid.dy
        assert np.abs(divergence).max() < 1e-8
        step = foam(grid, 0.025, 0.5, initial=rest, dt=2.0)
        assert 0 < np.abs(step.u).max() < np.abs(theirs.u).max() * 1.05


@needs_image
def test_a_flow_that_does_not_converge_and_a_nan_are_rejected():
    grid = Grid(16, 16, 2.0, 2.0)
    with openfoam() as foam:
        with pytest.raises(RuntimeError, match="converge"):
            foam(grid, 1e-6, 50.0)
        with pytest.raises(ValueError, match="finite"):
            foam(grid, 0.025, float("nan"))
        assert foam(grid, 0.025, 0.5).iterations > 10
