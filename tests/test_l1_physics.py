"""Signs and balances of the L1 modules that a run from steady state would not show."""

import numpy as np
import pytest

from minor.core.fields import Field, Mesh
from minor.data.reactor import load_reactor
from minor.neutronics.point_kinetics_1d import PointKinetics1D
from minor.thermal.loop_1d import Loop1D

ONE = Mesh("core", [1.0])
DATA = load_reactor("msre")


def one(**values):
    return {name: Field(name, [value], ONE) for name, value in values.items()}


def reactivity(module, fuel=0.0, graphite=0.0, **extra):
    inlet = module.inlet
    values = one(fuel_temperature=inlet + fuel, graphite_temperature=inlet + graphite, **extra)
    return module.solve_steady(values)[1]["reactivity"].values[0]


def test_feedback_has_the_coefficient_of_each_temperature_and_of_xenon():
    module = PointKinetics1D("msre")
    base = reactivity(module)
    fuel = DATA["fuel_temperature_coefficient"].value
    graphite = DATA["graphite_temperature_coefficient"].value
    assert reactivity(module, fuel=10) - base == pytest.approx(-10 * fuel)
    assert reactivity(module, graphite=10) - base == pytest.approx(-10 * graphite)
    assert reactivity(module, xenon_reactivity=-1e-3) - base == pytest.approx(1e-3)


def test_temperatures_are_weighted_with_the_flux_squared():
    module = PointKinetics1D("msre")
    cells = module.core.stop
    height, extrapolation = 1.67, 0.0889
    z = (np.arange(cells) + 0.5) * height / cells
    weight = np.sin(np.pi * (z + extrapolation) / (height + 2 * extrapolation)) ** 2
    profile = np.full(module.mesh.volumes.size, module.inlet)
    ramp = np.linspace(0, 1, cells) ** 2 * 20  # not symmetric, so the weighting shows
    profile[: cells] += ramp
    values = {
        "fuel_temperature": Field("fuel_temperature", profile, module.mesh),
        "graphite_temperature": Field("graphite_temperature", [module.inlet], ONE),
    }
    got = module.solve_steady(values)[1]["reactivity"].values[0] - reactivity(module)
    mean = np.dot(weight, ramp) / weight.sum()
    assert got == pytest.approx(-DATA["fuel_temperature_coefficient"].value * mean)


def test_a_given_mass_flow_wins_over_the_pump_fraction():
    module = PointKinetics1D("msre")
    assert reactivity(module, mass_flow_rate=0.0, flow_fraction=1.0) == pytest.approx(0, abs=1e-10)


def test_free_power_after_a_step_does_not_depend_on_the_substep():
    powers = []
    for substep in (0.01, 0.001):
        module = PointKinetics1D("msre", max_substep=substep)
        values = one(
            fuel_temperature=module.inlet,
            graphite_temperature=module.inlet,
            inserted_reactivity=1e-3,
        )
        state, _ = module.solve_steady(values)
        for _ in range(5):
            state, fields = module.advance(state, values, 1.0)
        powers.append(fields["power"].values[0])
    assert powers[0] == pytest.approx(powers[1], rel=2e-3)


def stored(module, state):
    return module.cell_capacity * state["salt"].sum() + module.graphite_capacity * state[
        "graphite"
    ].sum()


def test_without_a_sink_all_the_power_is_stored():
    module = Loop1D("msre")
    values = one(power=1e7)
    state, _ = module.solve_steady(values)
    after, _ = module.advance(state, one(power=1e7, sink_fraction=0.0), 20.0)
    assert stored(module, after) - stored(module, state) == pytest.approx(2e8, rel=1e-9)
    assert after["graphite"].mean() > state["graphite"].mean()


def test_decay_heat_reaches_the_coolant():
    module = Loop1D("msre")
    state, _ = module.solve_steady(one(power=1e7, prompt_power=9.3e6, decay_power=5e5))
    removed = np.sum(module.sink_conductance * (state["salt"] - module.coolant))
    assert removed == pytest.approx(9.8e6, rel=1e-6)
