from pathlib import Path

import numpy as np
import pytest

from minor.core.fields import Field, Mesh
from minor.steady import run_steady
from minor.testing import check_module_contract
from minor.thermal.loop_1d import Loop1D

CASE = Path(__file__).parents[1] / "cases" / "msre_loop.toml"
ONE = Mesh("core", [1.0])
POWER = 1e7


def inputs(power=POWER, **extra):
    return {name: Field(name, [value], ONE) for name, value in {"power": power, **extra}.items()}


def rise(module, temperature, power=POWER):
    """Across the heated path: from the last to the first cell of the heat exchanger."""
    hx = module.parts["heat_exchanger"]
    return temperature[hx.start - 1] - temperature[hx.stop - 1], power / module.capacity_rate


@pytest.mark.parametrize("inlet", ["sink", "prescribed"])
def test_contract(inlet):
    check_module_contract(Loop1D("msre", inlet=inlet), inputs())


def test_steady_temperature_rise_and_energy_balance():
    module = Loop1D("msre")
    _, fields = module.solve_steady(inputs())
    salt = fields["fuel_temperature"].values
    got, expected = rise(module, salt)
    assert got == pytest.approx(expected, rel=5e-3)
    removed = np.sum(module.sink_conductance * (salt - module.coolant))
    assert removed == pytest.approx(POWER, rel=1e-6)
    assert fields["inlet_temperature"].values[0] == pytest.approx(908.15, abs=0.2)
    assert fields["graphite_temperature"].values.size == module.parts["core"].stop


@pytest.mark.parametrize("cells", [100, 200, 400])
def test_core_profile_matches_the_integral_of_the_heating(cells):
    module = Loop1D("msre", cells=cells, inlet="prescribed")
    _, fields = module.solve_steady(inputs())
    core = module.parts["core"]
    computed = fields["fuel_temperature"].values[core]
    heat = module.fission_share[core] * POWER
    before = np.cumsum(heat) - heat
    # the value of a cell is the temperature at its centre
    entering = computed[0] - 0.5 * heat[0] / module.capacity_rate
    exact = entering + (before + 0.5 * heat) / module.capacity_rate
    np.testing.assert_allclose(computed, exact, atol=0.01 * (exact[-1] - exact[0]))


def test_prescribed_temperature_is_the_one_leaving_the_exchanger():
    module = Loop1D("msre", inlet="prescribed")
    _, fields = module.solve_steady(inputs(inlet_temperature=900.0))
    hx = module.parts["heat_exchanger"]
    np.testing.assert_allclose(fields["fuel_temperature"].values[hx], 900.0, atol=1e-4)
    assert "inlet_temperature" not in fields


def test_a_cooler_exit_travels_round_to_the_core():
    module = Loop1D("msre", inlet="prescribed")
    state, _ = module.solve_steady(inputs(power=0.0))
    cold = inputs(power=0.0, inlet_temperature=898.15)
    first = module.parts["core"].start
    early = late = None
    for step in range(200):
        state, fields = module.advance(state, cold, 0.1)
        if step == 20:
            early = fields["fuel_temperature"].values[first]
    late = fields["fuel_temperature"].values[first]
    # line 102, downcomer and lower plenum take about 8 s
    assert early == pytest.approx(908.15, abs=0.1) and late == pytest.approx(898.15, abs=0.5)


def test_steady_state_without_flow_is_refused():
    with pytest.raises(ValueError, match="flow"):
        Loop1D("msre").solve_steady(inputs(flow_fraction=0.0))


def test_the_case_converges():
    fields = run_steady(CASE).fields
    assert fields["power"].values[0] == POWER
    assert fields["fuel_temperature"].values.size > 150
    assert 180e-5 < fields["reactivity"].values[0]


def test_mixing_levels_names_the_field(tmp_path):
    case = tmp_path / "mixed.toml"
    case.write_text('reactor = "msre"\n[modules]\nneutronics = "point_kinetics_drift"\nthermal = "loop_1d"\n')
    with pytest.raises(ValueError, match="fuel_temperature"):
        run_steady(case)
