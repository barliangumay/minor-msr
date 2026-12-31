import runpy
import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.transient import run_transient

ROOT = Path(__file__).parents[1]
DATA = tomllib.loads((ROOT / "minor/data/benchmarks/msre_pump.toml").read_text())
VALIDATION = ROOT / "validation/msre_pump"


def test_benchmark_data():
    startup, coast = DATA["startup"], DATA["coastdown"]
    assert len(startup["time"]) == len(startup["reactivity"]) == len(startup["sigma"]) == 48
    assert startup["reactivity"][13] == 279.13e-5 and startup["reactivity"][47] == 204.51e-5
    assert len(coast["time"]) == len(coast["reactivity"]) == len(coast["sigma"]) == 73
    assert coast["reactivity"][0] == 205.06e-5
    for test in (startup, coast):
        assert len(test["flow_time"]) == len(test["flow_fraction"])
        assert np.all(np.diff(test["flow_time"]) > 0)


def test_recorded_errors_are_reproduced():
    errors = runpy.run_path(str(VALIDATION / "run.py"))["run"]()["mean_error_pcm"]
    recorded = tomllib.loads((VALIDATION / "results.toml").read_text())["mean_error_pcm"]
    for name in ("startup", "coastdown"):
        assert np.isfinite(errors[name])
        assert errors[name] == pytest.approx(recorded[name], abs=0.5)


def test_a_transient_keeps_the_profile_of_every_step():
    series = run_transient(ROOT / "cases/msre_loop.toml", duration=2.0, dt=0.5)
    assert series["power"].shape == (5,)
    assert series["fuel_temperature"].shape[0] == 5 and series["fuel_temperature"].shape[1] > 150
    np.testing.assert_allclose(series["fuel_temperature"][-1], series["fuel_temperature"][0])
