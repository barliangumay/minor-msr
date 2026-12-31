"""Freezing and melting of the salt in L1: hand balances."""

import dataclasses
import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.components.network import Network, Pipe
from minor.core.fields import Field
from minor.data.salt import load_salt
from minor.design.plant import smr_thermal
from minor.thermal.plant_1d import Core, PlantLoops, Sink

SALT = load_salt("msre_fuel")
LIQUIDUS, CP = SALT.liquidus, SALT.heat_capacity(900.0)
RATE, BELOW = 1e4, 100.0  # W/K over the pipe, K between liquidus and sink


def still_loop(sink_temperature, **options):
    """Two pipes without pump or heights: the salt stays where it is."""
    pipes = [Pipe("core", "a", "b", 1.0, 0.1, 10.0, cells=4), Pipe("cold", "b", "a", 1.0, 0.1, 10.0, cells=4)]
    network = Network(pipes, SALT, 900.0)
    core = Core("core", 0.0, 0.0, 1.0, {"core": 1.0}, 0.0)
    return PlantLoops(network, core, fuel_sinks=[Sink("cold", RATE, sink_temperature)], guess=900.0, **options)


def at_rest(thermal, temperature):
    x = np.full(thermal.size, float(temperature))
    return {"temperature": x, "fuel_loops": np.zeros(1), "fuel_speeds": np.zeros(0)}


def run(thermal, state, seconds, dt=1.0, ledger=None):
    power = {"power": Field("power", [0.0], thermal.core_mesh)}
    for _ in range(round(seconds / dt)):
        state, fields = thermal.advance(state, power, dt, ledger)
    return state, fields


def mass_of_cold(thermal):
    return thermal.fuel.cell_mass[thermal.fuel.cells["cold"]].sum()


def test_the_fuel_salt_and_the_coolant_have_a_latent_heat():
    assert SALT.fusion == pytest.approx(355e3, rel=0.01)
    assert load_salt("nabf4_naf_coolant").fusion == pytest.approx(31 * 4184, rel=1e-3)


def test_salt_at_rest_freezes_in_the_time_of_the_hand_balance():
    thermal = still_loop(LIQUIDUS - BELOW, freezing=True)
    seconds = 0.5 * mass_of_cold(thermal) * SALT.fusion / (RATE * BELOW)
    state, fields = run(thermal, at_rest(thermal, LIQUIDUS), round(seconds))
    cold = thermal.fuel.cells["cold"]
    assert fields["fuel_temperature"].values[cold] == pytest.approx(LIQUIDUS, abs=1e-9)
    assert fields["fuel_solid_fraction"].values[cold] == pytest.approx(0.5 * round(seconds) / seconds, rel=1e-6)
    assert fields["fuel_solid_fraction"].values[thermal.fuel.cells["core"]] == pytest.approx(0.0)


def test_all_solid_salt_cools_again():
    thermal = still_loop(LIQUIDUS - BELOW, freezing=True)
    frozen = mass_of_cold(thermal) * SALT.fusion / (RATE * BELOW)
    state, fields = run(thermal, at_rest(thermal, LIQUIDUS), 3 * frozen, dt=frozen / 200)
    cold = thermal.fuel.cells["cold"]
    assert fields["fuel_solid_fraction"].values[cold] == pytest.approx(1.0)
    assert np.all(fields["fuel_temperature"].values[cold] < LIQUIDUS - 1)


def test_frozen_salt_melts_and_no_energy_is_lost():
    cold_thermal = still_loop(LIQUIDUS - BELOW, freezing=True)
    half = 0.5 * mass_of_cold(cold_thermal) * SALT.fusion / (RATE * BELOW)
    state, _ = run(cold_thermal, at_rest(cold_thermal, LIQUIDUS), half, dt=half / 100)
    warm = still_loop(LIQUIDUS + BELOW, freezing=True)
    ledger = []
    before = (warm.capacity * state["enthalpy"]).sum()
    state, fields = run(warm, state, 3 * half, dt=half / 100, ledger=ledger)
    made, taken = map(sum, zip(*ledger, strict=True))
    assert (warm.capacity * state["enthalpy"]).sum() - before == pytest.approx(made - taken, rel=1e-9)
    assert np.all(fields["fuel_solid_fraction"].values == 0.0)
    assert np.all(fields["fuel_temperature"].values[warm.fuel.cells["cold"]] > LIQUIDUS)


def test_above_freezing_nothing_changes():
    pumps_off = {"pump_drive": Field("pump_drive", [0.0], still_loop(900.0).core_mesh)}
    found = []
    for freezing in (False, True):
        thermal = smr_thermal(freezing=freezing)
        inputs = {"power": Field("power", [273e6], thermal.core_mesh)}
        state = thermal.solve_steady(inputs)[0]
        for _ in range(20):
            state = thermal.advance(state, inputs | pumps_off, 0.5)[0]
        found.append(state["temperature"])
    assert found[1] == pytest.approx(found[0], abs=1e-6)


def test_salt_without_latent_heat_cannot_freeze():
    thermal = still_loop(900.0)
    network = Network(thermal.fuel.pipes, dataclasses.replace(SALT, fusion=None), 900.0)
    with pytest.raises(ValueError, match="latent heat"):
        PlantLoops(network, thermal.core, freezing=True)


def test_energy_closes_while_flowing_salt_freezes():
    """Both fuel pumps off and no power: the steam generators keep cooling until salt freezes."""
    thermal = smr_thermal(freezing=True)
    state = thermal.solve_steady({"power": Field("power", [273e6], thermal.core_mesh)})[0]
    inputs = {"power": Field("power", [0.0], thermal.core_mesh),
              "pump_drive": Field("pump_drive", [0.0], thermal.core_mesh)}
    before = (thermal.capacity * state["temperature"]).sum()  # all liquid: h/cp is T
    ledger = []
    for _ in range(240):
        state, fields = thermal.advance(state, inputs, 0.5, ledger)
    made, taken = map(sum, zip(*ledger, strict=True))
    assert fields["coolant_solid_fraction"].values.max() > 0 or fields["fuel_solid_fraction"].values.max() > 0
    assert (thermal.capacity * state["enthalpy"]).sum() - before == pytest.approx(made - taken, rel=1e-6)
    assert fields["fuel_temperature"].values[fields["fuel_solid_fraction"].values < 1].min() >= LIQUIDUS - 1e-9


def test_freezing_leaves_the_moment_of_first_freezing_and_the_cases_above_it():
    """The study of MINOR-SMR, targets 1 and 4 of the plan."""
    path = Path(__file__).parents[1] / "studies/minor_smr_plant/freezing.toml"
    study = tomllib.loads(path.read_text())
    for case in study.values():
        for salt in ("fuel", "coolant"):
            assert case["frozen"][f"{salt}_freezes_at"] == pytest.approx(case["plain"][f"{salt}_freezes_at"], abs=0.5)
    assert study["fuel_pumps_runback_after_40"]["frozen"]["highest_fuel"] == study["fuel_pumps_runback_after_40"]["plain"]["highest_fuel"]


def test_a_steady_state_below_freezing_is_refused():
    """The steady solver knows no latent heat: its answer would not stand still."""
    thermal = smr_thermal(freezing=True)
    with pytest.raises(ValueError, match="freez"):
        thermal.solve_steady({"power": Field("power", [20e6], thermal.core_mesh)})
