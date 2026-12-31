import math
from pathlib import Path

import numpy as np
import pytest

from minor.neutronics.point_kinetics import PointKineticsDrift
from minor.testing import check_module_contract
from minor.thermal.lumped import LumpedLoop
from minor.transient import run_transient

CASE = Path(__file__).parents[1] / "cases" / "msre_l0.toml"
STEP = 1e-3  # inserted reactivity


def modules(feedback=True, flow=True):
    neutronics, thermal = PointKineticsDrift("msre"), LumpedLoop("msre")
    if not feedback:
        neutronics.fuel_coefficient = neutronics.graphite_coefficient = 0.0
    if not flow:
        neutronics.core_time = math.inf
    return {"neutronics": neutronics, "thermal": thermal}


def step(_time):
    return STEP


def test_modules_pass_the_full_contract():
    from minor.steady import run_steady

    fields = run_steady(CASE).fields
    for module in modules().values():
        check_module_contract(module, fields)


def test_undisturbed_reactor_stays_at_the_steady_state():
    result = run_transient(CASE, duration=100.0, dt=0.5)
    for name in ("power", "fuel_temperature", "graphite_temperature"):
        np.testing.assert_allclose(result[name], result[name][0], rtol=1e-8)
    assert result["time"][-1] == pytest.approx(100.0)


def exact_stationary_power(neutronics, time):
    """Point kinetics with stationary fuel and a reactivity step, solved by eigenvalues."""
    beta, lam = neutronics.fractions, neutronics.decay
    generation = neutronics.generation_time
    matrix = np.zeros((7, 7))
    matrix[0, 0] = (STEP - beta.sum()) / generation
    matrix[0, 1:] = lam
    matrix[1:, 0] = beta / generation
    matrix[1:, 1:] = np.diag(-lam)
    start = np.concatenate([[1.0], beta / generation / lam]) * neutronics.power
    values, vectors = np.linalg.eig(matrix)
    return (vectors @ (np.exp(values * time) * np.linalg.solve(vectors, start)))[0].real


def test_zero_flow_step_matches_the_exact_solution_at_first_order():
    errors = []
    for dt in (0.02, 0.01):
        setup = modules(feedback=False, flow=False)
        power = run_transient(CASE, 5.0, dt, reactivity=step, modules=setup)["power"]
        exact = exact_stationary_power(setup["neutronics"], 5.0)
        errors.append(abs(power[-1] / exact - 1))
    assert errors[1] < 0.01
    assert errors[0] / errors[1] == pytest.approx(2, rel=0.15)


def test_circulating_fuel_grows_with_the_period_of_its_inhour_equation():
    setup = modules(feedback=False)
    neutronics = setup["neutronics"]
    result = run_transient(CASE, 300.0, 0.05, reactivity=step, modules=setup)
    time, power = result["time"], result["power"]
    measured = np.log(power[-1] / power[-1001]) / (time[-1] - time[-1001])

    beta, lam = neutronics.fractions, neutronics.decay
    tau_c, tau_l = neutronics.core_time, neutronics.loop_time
    loss = np.sum(beta * (1 - lam / (lam - np.expm1(-lam * tau_l) / tau_c)))
    # backward Euler grows by (1 - omega dt)^-1 per step
    omega = -np.expm1(-measured * 0.05) / 0.05
    removal = omega + lam - np.expm1(-(omega + lam) * tau_l) / tau_c
    rho = neutronics.generation_time * omega + beta.sum() - np.sum(lam * beta / removal)
    assert rho == pytest.approx(loss + STEP, rel=2e-3)


def test_feedback_brings_a_step_to_the_new_equilibrium():
    setup = modules()
    neutronics, thermal = setup["neutronics"], setup["thermal"]
    result = run_transient(CASE, 3000.0, 0.5, reactivity=step, modules=setup)
    fuel_per_watt = 1 / (2 * thermal.capacity_rate)
    graphite_per_watt = fuel_per_watt + thermal.graphite_fraction / thermal.conductance
    per_watt = (
        neutronics.fuel_coefficient * fuel_per_watt
        + neutronics.graphite_coefficient * graphite_per_watt
    )
    expected = neutronics.power - STEP / per_watt
    assert result["power"][-1] == pytest.approx(expected, rel=1e-4)
    assert result["power"].max() > expected


@pytest.mark.parametrize("dt", [0.0, -1.0, 20.0])
def test_bad_time_step_rejected(dt):
    with pytest.raises(ValueError, match="time step"):
        run_transient(CASE, 100.0, dt)
