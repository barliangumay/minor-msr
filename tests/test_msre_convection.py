import runpy
import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.data.reactor import load_reactor
from minor.steady import run_steady

ROOT = Path(__file__).parents[1]
DATA = tomllib.loads((ROOT / "minor/data/benchmarks/msre_convection.toml").read_text())
VALIDATION = ROOT / "validation/msre_convection"


def test_benchmark_data():
    time, power = np.array(DATA["time"]), np.array(DATA["power"])
    assert time[0] == 0 and 350 * 60 <= time[-1] <= 360 * 60
    assert power.max() == pytest.approx(354e3, rel=0.05) and power[0] == 4.1e3
    for name in ("power", "inlet_temperature", "outlet_temperature"):
        assert len(DATA[name]) == time.size


def test_u233_reactor_uses_the_msre_loop():
    u233 = load_reactor("msre_u233")
    assert u233.loop == "msre" and sum(u233["delayed_fractions"].value) == pytest.approx(298.23e-5)


def test_the_test_starts_in_natural_circulation():
    fields = run_steady(ROOT / "cases/msre_convection.toml").fields
    assert fields["power"].values[0] == 4.1e3
    assert 0 < fields["mass_flow_rate"].values[0] < 0.05 * 169.747


def test_recorded_results_are_reproduced_and_power_follows_the_cooling():
    result = runpy.run_path(str(VALIDATION / "run.py"))["run"]()
    recorded = tomllib.loads((VALIDATION / "results.toml").read_text())
    np.testing.assert_allclose(result["power"] / 1e3, recorded["power_kW"], atol=1.0)
    at = dict(zip(DATA["time"], result["power"], strict=True))
    for before, after in ((20, 60), (80, 120), (140, 180), (200, 240)):
        assert at[after * 60] > at[before * 60]
