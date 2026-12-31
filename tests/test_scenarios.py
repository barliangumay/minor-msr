import math
from pathlib import Path

import numpy as np
import pytest

from minor.core.config import load_config
from minor.core.fields import Field
from minor.core.registry import build_modules
from minor.scenarios import drain_tank, load_change, loss_of_heat_sink, pump_trip
from minor.steady import run_steady
from minor.testing import check_module_contract
from minor.transient import run_transient

CASES = Path(__file__).parents[1] / "cases"
PLANT = CASES / "msre_plant.toml"


def modules(*without):
    built = build_modules(load_config(PLANT))
    return {slot: module for slot, module in built.items() if slot not in without}


def test_plant_steady_state_keeps_the_design_temperatures():
    fields = run_steady(PLANT).fields
    assert fields["inlet_temperature"].values[0] == pytest.approx(908.15, abs=1e-6)
    assert fields["xenon_reactivity"].values[0] < 0
    for module in modules().values():
        check_module_contract(module, fields)


def test_plant_at_rest_stays_at_rest():
    result = run_transient(PLANT, 200.0, 0.5)
    for name in ("power", "fuel_temperature", "inlet_temperature", "xenon_reactivity"):
        np.testing.assert_allclose(result[name], result[name][0], rtol=1e-7)


def test_heat_without_a_sink_stays_in_the_plant():
    plant = modules("xenon", "decay_heat")
    result = run_transient(PLANT, 100.0, 0.1, modules=plant, **loss_of_heat_sink())
    thermal = plant["thermal"]
    stored = (
        thermal.fuel_capacity * result["fuel_temperature"]
        + thermal.graphite_capacity * result["graphite_temperature"]
        + thermal.loop_capacity * result["inlet_temperature"]
    )
    released = np.sum(result["power"][1:]) * 0.1
    assert stored[-1] - stored[0] == pytest.approx(released, rel=1e-6)
    assert result["power"][-1] < result["power"][0]
    assert result["inlet_temperature"][-1] > result["inlet_temperature"][0]


def test_power_follows_the_load():
    plant = modules("xenon", "decay_heat")
    result = run_transient(PLANT, 4000.0, 0.5, modules=plant, **load_change(0.5, ramp=60.0))
    thermal = plant["thermal"]
    removed = 0.5 * thermal.sink_conductance * (result["inlet_temperature"][-1] - thermal.sink)
    assert result["power"][-1] == pytest.approx(removed, rel=0.01)
    assert result["power"][-1] == pytest.approx(5e6, rel=0.35)


def test_stopped_pump_adds_back_the_circulation_loss():
    plant = modules("xenon", "decay_heat")
    neutronics = plant["neutronics"]
    neutronics.fuel_coefficient = neutronics.graphite_coefficient = 0.0
    trip = pump_trip(coast_time=1e-9)
    result = run_transient(PLANT, 150.0, 0.05, modules=plant, **trip)
    time, power = result["time"], result["power"]
    measured = np.log(power[-1] / power[-401]) / (time[-1] - time[-401])
    omega = -np.expm1(-measured * 0.05) / 0.05  # backward Euler
    beta, lam = neutronics.fractions, neutronics.decay
    rho = neutronics.generation_time * omega + np.sum(beta * omega / (omega + lam))
    loss = np.sum(
        beta
        * (
            1
            - lam
            / (lam - np.expm1(-lam * neutronics.loop_time) / neutronics.core_time)
        )
    )
    assert rho == pytest.approx(loss, rel=5e-3)


def test_pump_trip_with_feedback_settles_hotter():
    result = run_transient(PLANT, 120.0, 0.1, **pump_trip())
    assert result["fuel_temperature"][-1] > result["fuel_temperature"][0]
    assert all(math.isfinite(v) for v in result["power"])


def test_load_change_needs_a_module_with_a_sink():
    with pytest.raises(ValueError, match="sink"):
        run_transient(CASES / "msre_l0.toml", 10.0, 0.1, **loss_of_heat_sink())


def test_drained_salt_heats_until_the_cooling_wins():
    result = drain_tank("msre", hours=10.0)
    time, temperature = result["time"], result["temperature"]
    assert result["decay_power"][0] == pytest.approx(0.064e7, rel=0.03)
    assert np.all(np.diff(temperature) >= 0)
    assert np.interp(3 * 3600, time, result["decay_power"]) < 1.5e5
    assert temperature[-1] == pytest.approx(temperature[-2], abs=1e-6)


@pytest.mark.parametrize(
    "bad",
    [{"hours": -1.0}, {"hours": 1e-5}, {"cooling": -1e6}, {"cooling": math.nan}],
)
def test_drain_rejects_values_that_would_give_wrong_temperatures(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        drain_tank("msre", **bad)


def test_a_sink_cannot_heat_the_salt():
    with pytest.raises(ValueError, match="sink"):
        run_transient(PLANT, 1.0, 0.5, sink=lambda _time: -1.0)


@pytest.mark.parametrize("duration, dt", [(10.0, 3.0), (1.0, 0.6), (math.inf, 1.0)])
def test_duration_must_be_a_whole_number_of_steps(duration, dt):
    with pytest.raises(ValueError, match="time step"):
        run_transient(PLANT, duration, dt)


def test_load_change_rejects_an_infinite_load():
    with pytest.raises(ValueError, match="fraction"):
        load_change(math.inf)


def test_failed_step_says_when():
    with pytest.raises(RuntimeError, match="t = .*dt = 1"):
        run_transient(CASES / "msre_l0.toml", 60.0, 1.0, reactivity=lambda _time: 3e-3)


def test_history_stays_short_while_the_pump_is_stopped():
    neutronics = modules()["neutronics"]
    fields = run_steady(PLANT).fields
    given = {name: fields[name] for name in neutronics.inputs}
    state, _ = neutronics.solve_steady(given)
    stopped = {**given, "flow_fraction": Field("flow_fraction", [0.0], neutronics.mesh)}
    for _ in range(50):
        state, _ = neutronics.advance(state, stopped, 0.1)
    assert len(state["history"]) <= 3
