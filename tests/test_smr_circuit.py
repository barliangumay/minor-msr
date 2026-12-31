"""The primary circuit in the design file against the study that picked it."""

import importlib.util
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from minor.design.circuit import balance
from minor.design.layout import fuel_loop, length
from minor.design.reference import load_circuit, load_design
from minor.design.smr import assess, load_limits

STUDY = Path(__file__).parents[1] / "studies/minor_smr_circuit"


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location("circuit_run", STUDY / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_design_file_holds_the_picked_circuit():
    results = tomllib.loads((STUDY / "results.toml").read_text())
    design = load_design()
    for part, values in results["design"].items():
        for name, value in values.items():
            assert design[part][name] == pytest.approx(value, rel=1e-3), f"{part}.{name}"
    for end in ("cold", "hot"):
        assert design["coolant"][f"{end}_temperature"] == pytest.approx(
            results["choice"][f"coolant_{end}"])


def test_the_circuit_of_the_design_file_meets_every_limit_and_closes(run):
    limits, circuit = load_limits(), load_circuit()
    out = balance(circuit, load_design()["core"], limits)
    assert run.broken(circuit, out, limits) == []
    assert out["energy_error"] < 1e-6
    assert out["salt_volume"]["total"] == pytest.approx(load_design()["salt"]["outside_core"], rel=1e-3)


def test_a_limit_nobody_meets_is_named(run):
    few = {"loops": (2,), "tube": run.RANGES["tube"][:1], "pitch_ratio": (1.3, 1.4),
           "tube_speed": (2.5, 3.0), "coolant_cold": (708.15,), "coolant_hot": (866.5,),
           "baffle_spacing": (0.285,)}
    rows = run.candidates(load_limits() | {"pump_head_limit": 0.1}, load_design()["core"], few)
    with pytest.raises(ValueError, match="pump_head_limit"):
        run.pick(rows)


def test_limits_that_exclude_each_other_are_named(run):
    rows = [{"broken": ["tube_length_limit"]}, {"broken": ["pump_head_limit"]},
            {"broken": ["tube_length_limit", "coolant_drop_limit"]}]
    with pytest.raises(ValueError, match="tube_length_limit 2 of 3") as error:
        run.pick(rows)
    assert "pump_head_limit 1 of 3" in str(error.value)


def test_an_exchanger_with_too_little_area_breaks_a_limit(run):
    limits, core, circuit = load_limits(), load_design()["core"], load_circuit()
    short = replace(circuit, exchanger=replace(circuit.exchanger, length=2.0))
    out = balance(short, core, limits)
    assert out["area"]["built"] < out["area"]["needed_clean"]
    assert "area_allowance" in run.broken(short, out, limits)


def test_the_burnup_was_made_with_nearly_the_salt_of_the_design_file():
    """D1 is done when a round changes the salt by less than 2 %."""
    burnt = tomllib.loads((STUDY.parent / "minor_smr_burnup/long_life_purge10_circuit3.toml").read_text())
    design, limits = load_design(), load_limits()
    peaks = {"power_peak": 2, "power_radial": 1.5, "fast_flux": 1e13}
    then, now = (assess(design["core"], peaks, limits | {"loop_volume": v})["salt_volume"]
                 for v in (burnt["design"]["salt_outside"], design["salt"]["outside_core"]))
    assert now == pytest.approx(then, rel=0.02)


def test_the_pipes_of_the_design_file_are_those_of_the_layout():
    design, limits = load_design(), load_limits()
    loop = fuel_loop(design, limits)
    assert design["pipes"]["pipe_length"] == pytest.approx(length(loop["hot"]) + length(loop["cold"]), rel=1e-3)
