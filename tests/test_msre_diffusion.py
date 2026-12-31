"""MSRE R-Z diffusion with cross sections from OpenMC, against OpenMC on the same model."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.neutronics.msre_rz import (
    area_fractions,
    load_msre_xs,
    msre_grid,
    solve_msre,
)

XS = load_msre_xs()


def test_cells_on_a_boundary_keep_the_volume_of_each_region():
    edges = np.array([0.0, 0.3, 0.35, 1.0])
    for radial, measure in ((True, lambda e: np.diff(e**2)), (False, np.diff)):
        cells = np.linspace(0, 1.0, 8)
        fractions = area_fractions(cells, edges, radial)
        assert fractions.sum(axis=1) == pytest.approx(1.0)
        assert measure(cells) @ fractions == pytest.approx(measure(edges))


def test_keff_and_temperature_coefficients_against_openmc():
    grid = msre_grid(XS, 39, 59)
    base = solve_msre(grid, XS)
    assert base.k == pytest.approx(XS["base_keff"], abs=0.01)
    seeds = tomllib.loads(
        (Path(__file__).parents[1] / "validation" / "msre_openmc" / "results.toml").read_text()
    )
    for case, temperatures in (("fuel", (1, 0)), ("graphite", (0, 1))):
        fuel, graphite = (XS["temperature"] + on * XS["step"] for on in temperatures)
        hot = solve_msre(grid, XS, fuel, graphite)
        ours = (1 / base.k - 1 / hot.k) / XS["step"]
        mean, error = seeds[f"{case}_temperature_coefficient_per_K"]
        assert ours == pytest.approx(mean, abs=3 * error), case


def test_temperature_outside_the_table_is_rejected():
    grid = msre_grid(XS, 8, 12)
    with pytest.raises(ValueError, match="table"):
        solve_msre(grid, XS, fuel_temperature=600.0)
    with pytest.raises(ValueError, match="table"):
        solve_msre(grid, XS, graphite_temperature=np.full(grid.shape, 1300.0))


@pytest.mark.parametrize("case", ["base", "fuel", "graphite"])
def test_every_region_has_usable_cross_sections(case):
    for name in ("diffusion", "removal", "production", "kappa", "scatter"):
        assert np.isfinite(XS[f"{case}_{name}"]).all(), name
    assert (XS[f"{case}_diffusion"] > 0).all()
    assert (XS[f"{case}_removal"] > 0).all()
    assert (XS[f"{case}_scatter"] >= 0).all()


def test_recorded_comparison():
    path = Path(__file__).parents[1] / "validation" / "msre_diffusion" / "results.toml"
    r = tomllib.loads(path.read_text(encoding="utf-8"))
    assert r["keff_diffusion"] == pytest.approx(r["keff_openmc"], abs=0.01)
    assert r["power_rms_difference"] < 0.1


def test_the_table_of_the_detailed_model_fits_the_same_solver():
    detailed = load_msre_xs("msre_xs_detailed")
    assert detailed.keys() == XS.keys()
    for name, value in detailed.items():
        assert np.shape(value) == np.shape(XS[name]), name
    grid = msre_grid(detailed, 39, 59)
    assert solve_msre(grid, detailed).k == pytest.approx(detailed["base_keff"], abs=0.02)
