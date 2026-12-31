"""Natural period of oscillation of the MSRE, ORNL-TM-1647 figure 29."""

import importlib.util
import tomllib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
FOLDER = ROOT / "validation/msre_oscillation"


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location("msre_oscillation", FOLDER / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("power", [0.075e6, 10e6])
def test_the_start_is_steady_at_the_design_inlet(run, power):
    simulation = run.plant(power)
    inlet = simulation.modules["thermal"].inlet
    assert simulation.fields["inlet_temperature"].values[0] == pytest.approx(inlet, abs=0.3)
    simulation.step(5.0)
    assert simulation.fields["power"].values[0] == pytest.approx(power, rel=1e-6)


def test_the_period_at_5_MW(run):
    period, _ = run.period(5e6, 143.0, steps=100)
    assert period == pytest.approx(143.0, rel=0.05)


def test_recorded_periods_follow_the_measured_ones():
    result = tomllib.loads((FOLDER / "results.toml").read_text())
    ratio = np.array(result["ratio"])
    assert np.all(np.abs(ratio - 1) < 0.15)
    assert result["rms_relative_error"] < 0.10
    assert result["largest_change_half_step"] < 0.02
