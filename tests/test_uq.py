"""Sampling, sensitivity and the reduced-order model, on functions with known answers."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.uq.reduced import ReducedModel
from minor.uq.sampling import latin_hypercube, regression_coefficients

RANGES = {"a": (0.0, 1.0), "b": (-2.0, 2.0)}


def test_latin_hypercube_fills_every_stratum_once():
    s = latin_hypercube(RANGES, 50, seed=1)
    for name, (low, high) in RANGES.items():
        strata = ((s[name] - low) / (high - low) * 50).astype(int)
        assert sorted(strata) == list(range(50))
    assert latin_hypercube(RANGES, 50, seed=1)["a"] == pytest.approx(s["a"])


def test_regression_coefficients_of_a_linear_function():
    s = latin_hypercube(RANGES, 200, seed=2)
    y = 3 * s["a"] + 0.5 * s["b"]
    src, r2 = regression_coefficients(s, y)
    # standardised: coefficient * std(x) / std(y)
    assert src["a"] == pytest.approx(3 * s["a"].std() / y.std())
    assert src["b"] == pytest.approx(0.5 * s["b"].std() / y.std())
    assert r2 == pytest.approx(1.0)


def field(p):
    x = np.linspace(0, 1, 40)
    return p["a"] * np.sin(np.pi * x) + p["b"] * x**2


def test_reduced_model_reproduces_a_two_mode_field():
    train = latin_hypercube(RANGES, 30, seed=3)
    rows = [dict(zip(train, v, strict=True)) for v in zip(*train.values(), strict=True)]
    model = ReducedModel(RANGES, rows, np.array([field(r) for r in rows]))
    assert model.modes == 2
    point = {"a": 0.31, "b": 0.77}
    assert model(point) == pytest.approx(field(point), abs=1e-6)


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="range"):
        latin_hypercube({"a": (1.0, 1.0)}, 10)
    with pytest.raises(ValueError, match="samples"):
        latin_hypercube(RANGES, 1)
    rows = [{"a": 0.1 * i, "b": 0.2 * i} for i in range(5)]
    model = ReducedModel(RANGES, rows, np.array([field(r) for r in rows]))
    with pytest.raises(ValueError, match="outside"):
        model({"a": 1.5, "b": 0.0})


def test_recorded_studies_of_the_msre():
    folder = Path(__file__).parents[1] / "validation" / "uncertainty"
    study = tomllib.loads((folder / "results.toml").read_text(encoding="utf-8"))
    for name in ("keff", "circulation_loss_pcm", "outlet_temperature_K"):
        low, high = study[name]["interval_95"]
        assert low < study[name]["mean"] < high and study[name]["r2"] > 0.95
    assert study["keff"]["interval_95"][1] - study["keff"]["interval_95"][0] < 0.03
    reduced = tomllib.loads((folder / "results_reduced.toml").read_text(encoding="utf-8"))
    for name in ("power", "salt_temperature", "graphite_temperature", "delayed_source"):
        assert reduced[name]["error"] < 1e-3
