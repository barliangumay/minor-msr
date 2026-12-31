"""The text written for TRANSFORM, and one small run if its Docker image is there."""

import re
import warnings

import numpy as np
import pytest

from minor.adapters import transform
from minor.adapters.transform import _list, _ring, _table, available, model, run
from minor.components.network import Network, Pipe
from minor.coupling.plant import (
    first_guess,
    msre_kinetics,
    msre_network,
    msre_thermal,
    msre_with_coolant,
)
from minor.data.salt import SaltRangeWarning, load_salt
from minor.design.plant import smr_kinetics, smr_thermal
from minor.species.decay_heat import DecayHeat
from minor.thermal.plant_1d import PlantLoops, Sink


def _start(thermal, kinetics, power):
    fields = first_guess(thermal, power)
    return thermal.solve_steady({"power": fields["power"]})[0] | {
        "precursors": kinetics.solve_steady(fields)[0]["precursors"]}


@pytest.fixture(scope="module")
def msre():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SaltRangeWarning)
        whole = msre_thermal(cells=100)
        network, core = msre_network(cells=20)  # few cells keep the compilation short
        cells = whole.fuel.cells["heat_exchanger"]
        sink = Sink("heat_exchanger", whole.sink[cells].sum(), 852.0)
        thermal = PlantLoops(network, core, fuel_sinks=[sink], guess=whole.guess)
        kinetics = msre_kinetics(thermal.fuel, thermal.core)
        return thermal, kinetics, _start(thermal, kinetics, kinetics.power)


def test_arrays_are_written_with_braces():
    assert _list([1, 2.5]) == "{1, 2.5}"
    assert _list([[1, 2], [3, 4]]) == "{{1, 2}, {3, 4}}"


def test_loops_that_are_alike_become_copies():
    fuel = smr_thermal().fuel
    ring = [(fuel.pipes[i].name, n) for i, n in _ring(fuel)]
    assert ring == [("pump_a", 2), ("tubes_a", 2), ("cold_a", 2), ("lower_plenum", 1), ("core", 1),
                    ("upper_plenum", 1), ("hot_a", 2)]


def test_ring_holds_all_salt():
    fuel = smr_thermal().fuel
    assert sum(fuel.pipes[i].volume * n for i, n in _ring(fuel)) == pytest.approx(fuel.volumes.sum())


def test_loops_that_differ_are_refused():
    """Two branches of unlike length are not copies; the text would lose one of them."""
    salt = load_salt("msre_fuel")
    pump = next(p.pump for p in msre_thermal(cells=100).fuel.pipes if p.pump)
    pipes = [Pipe("pump", "a", "b", 1.0, 0.1, 10.0, cells=2, pump=pump),
             Pipe("branch_a", "b", "a", 1.0, 0.1, 5.0, cells=2),
             Pipe("branch_b", "b", "a", 2.0, 0.1, 5.0, cells=2)]
    with pytest.raises(ValueError, match="one ring"):
        _ring(Network(pipes, salt, 900.0))


def test_table_passes_its_points():
    text = _table("share", [0.0, 1.0, 3.0], [0.0, 1.0, 0.5])
    assert "constant Real x_[:] = {0, 1, 3}" in text and "constant Real y_[:] = {0, 1, 0.5}" in text


def test_pressures_at_the_start_close_the_loop(msre):
    """What the pump lifts is lost again on the way round: the first pressure less the last is the head."""
    thermal, kinetics, start = msre
    text = model(thermal, kinetics, start)
    pressures = [[float(v) for v in m.split(",")] for m in re.findall(r"ps_start=\{([^}]*)\}", text)]
    pipe = next(p for p in thermal.fuel.pipes if p.pump)
    assert pressures[0][0] - pressures[-1][-1] == pytest.approx(pipe.pump[0], rel=0.05)


def test_all_heat_and_precursors_are_placed(msre):
    thermal, kinetics, start = msre
    text = model(thermal, kinetics, start)
    born = [float(v) for m in re.findall(r"_born\[\d+\] = \{([^}]*)\}", text) for v in m.split(",")]
    assert sum(born) == pytest.approx(kinetics.births.sum())


def test_unknown_names_are_refused(msre):
    with pytest.raises(ValueError, match="unknown disturbances"):
        model(*msre, {"pumps": "0"})
    with pytest.raises(ValueError, match="weights"):
        model(*msre, weights="flux")


def test_salt_side_follows_the_joint():
    """MINOR-SMR has the fuel in the tubes, the MSRE the coolant."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SaltRangeWarning)
        smr = smr_thermal()
        text = model(smr, kinetics := smr_kinetics(smr), _start(smr, kinetics, kinetics.power),
                     decay=DecayHeat(mesh=smr.core_mesh))
        assert "shell_alpha[20]" in text and "Real afterheat = 273000000*rates*stored" in text
        msre = msre_with_coolant(cells=100)
        kinetics = msre_kinetics(msre.fuel, msre.core)
        text = model(msre, kinetics, _start(msre, kinetics, kinetics.power))
        assert "heat_exchanger_alpha[9]" in text and "tubes_alpha" not in text


def test_laws_of_l1_replace_those_of_the_library(msre):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SaltRangeWarning)
        smr = smr_thermal()
        kinetics = smr_kinetics(smr)
        text = model(smr, kinetics, _start(smr, kinetics, kinetics.power), laws="l1")
    assert "Nus_SinglePhase_2Region" not in text and "Nu_Grimison" not in text
    assert "function nusselt_l1" in text and "function colburn_l1" in text
    with pytest.raises(ValueError, match="laws"):
        model(*msre, laws="gnielinski")


def test_run_without_image_says_what_to_do(monkeypatch):
    monkeypatch.setattr(transform, "available", lambda: False)
    with pytest.raises(RuntimeError, match="fetch.py"):
        run("", 1.0)


@pytest.mark.skipif(not available(), reason="no Docker image of TRANSFORM")
def test_prescribed_flow_loses_the_neutrons_of_l1(msre):
    """Eight times fewer cells than the study, so only a wide margin."""
    thermal, kinetics, _ = msre
    kinetics = msre_kinetics(thermal.fuel, thermal.core, power=10.0)
    loops = thermal.fuel.design_loops
    start = {"temperature": np.full(thermal.size, thermal.guess), "fuel_loops": loops,
             "fuel_speeds": np.array([1.0]),
             "precursors": kinetics._steady_precursors(thermal.fuel.flows(loops)) * kinetics.power}
    found = run(model(thermal, kinetics, start, flow="1", inlet=f"{thermal.guess}", hold_power=True,
                      settle=300), stop=1, settle=300)
    expected = kinetics.fractions.sum() - kinetics._emission(
        start["precursors"]) * kinetics.generation_time / kinetics.power
    assert found["loss"][-1] == pytest.approx(float(np.squeeze(expected)), rel=0.1)
    assert found["flow"][-1] == pytest.approx(170.0, rel=0.05)
