"""Generation time and delayed fractions of the MSRE from the R-Z flux and adjoint flux."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.coupling.coefficients import kinetics
from minor.neutronics.msre_rz import load_msre_xs, msre_grid, solve_msre

XS = load_msre_xs()
OPENMC = tomllib.loads(
    (Path(__file__).parents[1] / "validation" / "msre_openmc" / "results.toml").read_text()
)


@pytest.fixture(scope="module")
def l2():
    return kinetics(XS, msre_grid(XS, 39, 59))


def test_the_adjoint_problem_has_the_same_eigenvalue(l2):
    grid = msre_grid(XS, 39, 59)
    assert l2["adjoint_k"] == pytest.approx(solve_msre(grid, XS).k, rel=1e-6)


def test_generation_time_agrees_with_openmc(l2):
    mean, _ = OPENMC["generation_time_s"]
    assert l2["generation_time"] == pytest.approx(mean, rel=0.06)


def test_delayed_fractions_agree_with_openmc(l2):
    mean, _ = OPENMC["beta_effective"]
    assert l2["delayed_fractions"].sum() == pytest.approx(mean, rel=0.04)
    assert l2["delayed_fractions"] == pytest.approx(np.array(OPENMC["beta_groups"]), rel=0.12)
    assert (np.diff(l2["decay_constants"]) > 0).all()
