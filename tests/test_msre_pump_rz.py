"""Pump transients with the precursors on the R-Z grid."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.coupling.msre_pump import PumpModel

VALIDATION = Path(__file__).parents[1] / "validation/msre_pump"


@pytest.fixture(scope="module")
def model():
    return PumpModel(39, 59)


def test_stationary_fuel_loses_nothing(model):
    assert model.loss(model.steady(0.0)) == pytest.approx(0, abs=1e-9)


def test_effective_fraction_is_that_of_the_adjoint_calculation(model):
    from minor.coupling.coefficients import kinetics
    from minor.neutronics.msre_rz import load_msre_xs, msre_grid

    xs = load_msre_xs()
    expected = kinetics(xs, msre_grid(xs, 39, 59))["delayed_fractions"].sum()
    assert model.effective.sum() == pytest.approx(expected, rel=0.01)  # other temperature


def test_without_decay_the_flow_keeps_every_precursor(model):
    vessel, outside = model.steady(0.0)
    lost = model.decay.copy()
    source = model.source.copy()
    try:
        model.decay, model.source = np.full(6, 1e-12), source * 0
        inside = (vessel * model.salt * model.grid.volumes).sum(axis=(1, 2))
        a, b = model.step((vessel, outside), 1.0, 5.0)
        after = (a * model.salt * model.grid.volumes).sum(axis=(1, 2)) + (
            b.sum(axis=1) * model.outside_volume / model.outside_cells
        )
        assert after == pytest.approx(inside, rel=1e-10)
    finally:
        model.decay, model.source = lost, source


def test_the_loss_grows_with_the_flow(model):
    losses = [model.loss(model.steady(f)) for f in (0.0, 0.1, 0.5, 1.0)]
    assert losses == sorted(losses) and 180e-5 < losses[-1] < 260e-5


def test_recorded_result():
    r = tomllib.loads((VALIDATION / "results_rz.toml").read_text())
    assert r["mean_error_pcm"]["coastdown"] <= 13  # the range of the benchmark authors
    assert r["mean_error_pcm"]["startup"] < 25  # their range ends at 21
