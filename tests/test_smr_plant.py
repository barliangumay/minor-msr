"""MINOR-SMR as a network against the balance its sizes came from."""

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.core.fields import Field
from minor.design.circuit import balance
from minor.design.plant import smr_plant, smr_thermal
from minor.design.reference import load_circuit, load_design
from minor.design.smr import load_limits


@pytest.fixture(scope="module")
def thermal():
    return smr_thermal()


def test_steady_state_against_the_balance_of_the_design(thermal):
    """The balance prescribes the temperatures; here they follow from the heat transfer."""
    limits, found = load_limits(), balance(load_circuit(), load_design()["core"])
    power = Field("power", [limits["thermal_power"]], thermal.core_mesh)
    state, fields = thermal.solve_steady({"power": power})
    fuel, cells = fields["fuel_temperature"].values, thermal.fuel.cells
    coolant, lines = fields["coolant_temperature"].values, thermal.coolant.cells
    ends = {"fuel_hot": fuel[cells["pump_a"].stop - 1], "fuel_cold": fuel[cells["cold_a"].start],
            "coolant_hot": coolant[lines["coolant_hot_a"].start],
            "coolant_cold": coolant[lines["coolant_cold_a"].stop - 1]}
    for name, value in ends.items():
        assert value == pytest.approx(found["temperatures"][name], abs=1.0), name
    assert fields["mass_flow_rate"].values[0] == pytest.approx(found["flows"]["core"], rel=0.01)
    # pump head at the flow found, not at the design flow
    pump = thermal.fuel.pipes[thermal.fuel.pumps[0]].pump
    flow = thermal.fuel.flows(state["fuel_loops"])[thermal.fuel.pumps[0]] / found["flows"]["loop"]
    assert pump[1].head(1.0, flow) * pump[0] == pytest.approx(sum(found["drops"].values()), rel=0.01)


def test_salt_is_that_of_the_design(thermal):
    outside = sum(p.volume for p in thermal.fuel.pipes if p.name[-2:] in ("_a", "_b"))
    assert outside == pytest.approx(load_design()["salt"]["outside_core"], rel=1e-3)


def test_pump_trip_without_scram_lowers_the_power(thermal):
    plant = smr_plant(thermal)
    plant.tolerance = 1e-5
    for _ in range(20):
        plant.step(1.0, pump_drive=0.0)
    assert plant.fields["power"].values[0] < 0.95 * load_limits()["thermal_power"]
    assert plant.fields["mass_flow_rate"].values[0] < 0.3 * 1249
    for _ in range(3):  # one pump back on: the other loop runs backwards
        plant.step(5.0, pump_drive=[1.0, 0.0])
    flows = dict(zip((p.name for p in thermal.fuel.pipes), plant.fields["pipe_flow_rate"].values, strict=True))
    assert flows["hot_b"] < 0 < flows["hot_a"]


def test_kinetics_in_the_design_file_are_those_of_the_study():
    """Group shares as born, scaled to the effective total: the groups alone have few counts."""
    path = Path(__file__).parent.parent / "studies/minor_smr_plant/kinetics.toml"
    cases = tomllib.loads(path.read_text(encoding="utf-8"))["case"]
    case = min(cases, key=lambda c: abs(c["year"] - 16.5))
    ours, born = load_design()["kinetics"], np.array(case["beta_born"])
    assert ours["generation_time"] == pytest.approx(case["generation_time"], rel=0.01)
    assert ours["decay_constants"] == pytest.approx(case["decay_constants"], rel=0.01)
    assert ours["delayed_fractions"] == pytest.approx(sum(case["beta_effective"]) * born / born.sum(), rel=0.01)


def test_the_allowed_delay_of_the_steam_keeps_the_salt_liquid_with_fast_coasting_pumps():
    study = tomllib.loads((Path(__file__).parent.parent / "studies/minor_smr_plant/results.toml").read_text())["case"]
    delay = load_limits()["steam_cutback_delay"]
    for coast in ("1p7", "6p8"):
        assert study[f"fuel_pumps_runback_after_{delay:g}_coast_{coast}"]["fuel_freezes_at"] == math.inf
