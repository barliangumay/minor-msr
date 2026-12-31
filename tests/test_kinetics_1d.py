import numpy as np
import pytest

from minor.core.fields import Field, Mesh
from minor.neutronics.point_kinetics_1d import PointKinetics1D
from minor.testing import check_module_contract
from tests.test_transient import STEP, exact_stationary_power

INLET = 908.15


def inputs(module, flow=None, **extra):
    fields = {
        "fuel_temperature": Field("fuel_temperature", [INLET], Mesh("core", [1.0])),
        "graphite_temperature": Field("graphite_temperature", [INLET], Mesh("core", [1.0])),
        **extra,
    }
    if flow is not None:
        fields["flow_fraction"] = Field("flow_fraction", [flow], module.power_mesh)
    return fields


def advance(module, state, given, duration, dt):
    fields = None
    for _ in range(round(duration / dt)):
        state, fields = module.advance(state, given, dt)
    return state, fields


def test_contract_and_stationary_fuel_loses_nothing():
    module = PointKinetics1D("msre")
    check_module_contract(module, inputs(module))
    _, fields = module.solve_steady(inputs(module, flow=0.0))
    assert abs(fields["reactivity"].values[0]) < 1e-10


def integral_along_the_loop(module, points=20_000):
    """The same loss from the periodic solution of dC/dt = birth - decay C along one lap."""
    volume = module.mesh.volumes.sum()
    cells = np.repeat(np.arange(module.shape.size), points // module.shape.size)
    born = module.shape[cells] / (points // module.shape.size)
    worth = born / np.dot(born, born)
    step = volume / (module.mass_flow / module.cell_mass * module.mesh.volumes[0]) / born.size
    loss = 0.0
    for beta, decay in zip(module.fractions, module.decay, strict=True):
        a, amount = np.exp(-decay * step), np.empty(born.size)
        running = 0.0
        for k in range(born.size):
            running = running * a + beta * born[k] * (1 - a) / (decay * step)
            amount[k] = running
        amount += amount[-1] * a ** (np.arange(born.size) + 1) / (1 - a**born.size)
        loss += beta - decay * step * np.dot(amount, worth)
    return loss


def test_full_flow_loss_of_delayed_neutrons():
    module = PointKinetics1D("msre")
    _, fields = module.solve_steady(inputs(module))
    loss = fields["reactivity"].values[0]
    assert 200e-5 < loss < 260e-5
    assert loss == pytest.approx(integral_along_the_loop(module), rel=5e-3)


def test_zero_flow_step_matches_the_exact_solution():
    module = PointKinetics1D("msre")
    module.fuel_coefficient = module.graphite_coefficient = 0.0
    given = inputs(module, flow=0.0)
    state, _ = module.solve_steady(given)
    given["inserted_reactivity"] = Field("inserted_reactivity", [STEP], module.power_mesh)
    _, fields = advance(module, state, given, 5.0, 0.1)
    exact = exact_stationary_power(module, 5.0)
    assert fields["power"].values[0] == pytest.approx(exact, rel=5e-3)


def test_held_power_needs_less_reactivity_when_the_pump_stops():
    module = PointKinetics1D("msre", hold_power=True)
    state, fields = module.solve_steady(inputs(module))
    loss = fields["reactivity"].values[0]
    _, stopped = advance(module, state, inputs(module, flow=0.0), 900.0, 0.5)
    assert stopped["power"].values[0] == fields["power"].values[0]
    assert stopped["reactivity"].values[0] == pytest.approx(0.0, abs=0.01 * loss)


def test_loop_temperatures_are_read_in_the_core_only():
    module = PointKinetics1D("msre")
    hot_loop = np.full(module.mesh.volumes.size, INLET + 100)
    hot_loop[module.core] = INLET
    fields = inputs(module)
    fields["fuel_temperature"] = Field("fuel_temperature", hot_loop, module.mesh)
    _, result = module.solve_steady(fields)
    _, cold = module.solve_steady(inputs(module))
    assert result["reactivity"].values[0] == pytest.approx(cold["reactivity"].values[0])


def test_a_temperature_of_the_wrong_size_is_named():
    module = PointKinetics1D("msre")
    fields = inputs(module)
    fields["fuel_temperature"] = Field("fuel_temperature", [INLET] * 3, Mesh("x", [1.0] * 3))
    with pytest.raises(ValueError, match="fuel_temperature"):
        module.solve_steady(fields)
