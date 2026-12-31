"""CNRS benchmark step 2.1: frequency response, checked in the recorded results of the full run.

The solver itself is tested in test_cavity_transient.py; the run takes over an hour.
"""

import sys
import tomllib
from pathlib import Path

import pytest

from minor.data.cnrs import load_cnrs

RESULTS = Path(__file__).parents[1] / "validation" / "cnrs" / "results_transient.toml"
sys.path.insert(0, str(RESULTS.parent))

from point_kinetics import response  # noqa: E402


def test_recorded_full_run_passes():
    results = tomllib.loads(RESULTS.read_text(encoding="utf-8"))
    for name in ("gain", "phase_shift"):
        pairs = results[f"{name}_distance"]
        assert len(pairs) == len(results["frequency_Hz"]) == 7
        for frequency, (ours, farthest) in zip(results["frequency_Hz"], pairs, strict=True):
            assert ours <= farthest, (name, frequency)


def test_point_kinetics_follows_slow_cooling_and_misses_in_the_middle():
    point = tomllib.loads(RESULTS.with_name("results_point.toml").read_text(encoding="utf-8"))
    data = load_cnrs()
    gain, phase = response(1e-7, data, point["generation_time_s"], point["feedback_reactivity"])
    assert gain == pytest.approx(1.0, abs=1e-3) and abs(phase) < 0.1
    assert max(abs(v) for v in point["gain_minus_spatial"]) < 0.06
    assert max(abs(v) for v in point["phase_minus_spatial"]) < 8
