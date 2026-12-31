from pathlib import Path

import numpy as np
import pytest

from minor.coupling.picard import picard
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt
from minor.neutronics.point_kinetics import PointKineticsDrift, circulation_loss
from minor.steady import run_steady
from minor.testing import check_module_contract
from minor.thermal.lumped import LumpedLoop
from tests.dummies import MESH, ConstantPower, HeatedSalt

CASE = Path(__file__).parents[1] / "cases" / "msre_l0.toml"
MSRE = load_reactor("msre")


def value(name):
    return MSRE[name].value


def loss(tau_core, tau_loop=None):
    return circulation_loss(
        value("delayed_fractions"),
        value("decay_constants"),
        tau_core,
        value("loop_residence_time") if tau_loop is None else tau_loop,
    )


def test_msre_circulation_loss():
    assert loss(value("core_residence_time")) * 1e5 == pytest.approx(232, abs=1)


def test_loss_vanishes_for_stationary_fuel_and_for_no_loop():
    assert loss(1e12) == pytest.approx(0, abs=1e-9)
    assert loss(9.37, tau_loop=0.0) == pytest.approx(0, abs=1e-15)


def test_case_closes_energy_balance():
    fields = run_steady(CASE).fields
    power = fields["power"].values[0]
    inlet = value("core_inlet_temperature")
    outlet = 2 * fields["fuel_temperature"].values[0] - inlet
    heat = value("fuel_mass_flow_rate") * load_salt("msre_fuel").heat_capacity(inlet)
    assert power == value("thermal_power")
    assert heat * (outlet - inlet) == pytest.approx(power, rel=1e-6)


def test_graphite_is_hotter_by_its_heat_over_conductance():
    fields = run_steady(CASE).fields
    difference = fields["graphite_temperature"].values - fields["fuel_temperature"].values
    expected = value("graphite_heat_fraction") * 1e7 / value("graphite_fuel_conductance")
    assert difference[0] == pytest.approx(expected)


def test_required_reactivity_is_loss_minus_temperature_feedback():
    fields = run_steady(CASE).fields
    inlet = value("core_inlet_temperature")
    feedback = value("fuel_temperature_coefficient") * (
        fields["fuel_temperature"].values[0] - inlet
    ) + value("graphite_temperature_coefficient") * (
        fields["graphite_temperature"].values[0] - inlet
    )
    assert fields["reactivity"].values[0] == pytest.approx(
        loss(value("core_residence_time")) - feedback
    )


def test_zero_power_needs_only_the_circulation_loss():
    neutronics = PointKineticsDrift("msre", power=0.0)
    thermal = LumpedLoop("msre")
    result = run_steady(CASE, modules={"neutronics": neutronics, "thermal": thermal})
    assert result.fields["reactivity"].values[0] == pytest.approx(loss(9.37))


def test_precursors_satisfy_their_balance():
    result = run_steady(CASE)
    precursors = result.states["neutronics"]["precursors"]
    lam = np.array(value("decay_constants"))
    tau_c, tau_l = value("core_residence_time"), value("loop_residence_time")
    source = np.array(value("delayed_fractions")) / value("generation_time") * 1e7
    returning = precursors * np.exp(-lam * tau_l) / tau_c
    np.testing.assert_allclose(source + returning, (lam + 1 / tau_c) * precursors)


def test_modules_pass_the_steady_contract():
    fields = run_steady(CASE).fields
    for module in (PointKineticsDrift("msre"), LumpedLoop("msre")):
        check_module_contract(module, fields, steady_only=True)


@pytest.mark.parametrize("power", [-1.0, float("nan")])
def test_bad_power_rejected(power):
    with pytest.raises(ValueError, match="power"):
        PointKineticsDrift("msre", power=power)


def cycle():
    class Source(ConstantPower):
        inputs = frozenset({"fuel_temperature"})

        def solve_steady(self, inputs):
            self.level = 1000.0 - inputs["fuel_temperature"].values[0]
            return super().solve_steady(inputs)

    return {"neutronics": Source(0.0), "thermal": HeatedSalt(0.5)}


def guess():
    from minor.core.fields import Field

    return {"fuel_temperature": Field("fuel_temperature", [900.0], MESH)}


def test_picard_solves_a_coupled_pair():
    # P = 1000 - T and T = 900 + 0.5 P give P = 100/1.5
    result = picard(cycle(), guess(), tolerance=1e-10)
    assert result.fields["power"].values[0] == pytest.approx(100 / 1.5)
    assert result.iterations > 2


def test_picard_reports_divergence():
    with pytest.raises(RuntimeError, match="did not converge after 3"):
        picard(cycle(), guess(), tolerance=1e-12, max_iterations=3)


def test_picard_needs_a_guess_for_a_cycle():
    with pytest.raises(ValueError, match="initial guess"):
        picard(cycle(), {})


@pytest.mark.parametrize("bad", [{"tolerance": 0.0}, {"relaxation": 1.5}])
def test_picard_rejects_bad_settings(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        picard(cycle(), guess(), **bad)
