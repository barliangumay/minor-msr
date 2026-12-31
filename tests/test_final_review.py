"""Defects found by the review of the L1 branch."""

import pytest

from minor.core.fields import Field, Mesh
from minor.steady import run_steady
from minor.thermal.loop_1d import Loop1D

ONE = Mesh("core", [1.0])


def inputs(**values):
    return {name: Field(name, [value], ONE) for name, value in values.items()}


@pytest.mark.parametrize("dt", [0.5, 1.0])
def test_a_pump_restart_stays_within_the_temperatures_it_started_with(dt):
    module = Loop1D("msre", flow="momentum")
    state, fields = module.solve_steady(inputs(power=1e6, pump_fraction=0.0))
    start = fields["fuel_temperature"].values
    for _ in range(10):
        state, fields = module.advance(state, inputs(power=1e6, pump_fraction=1.0), dt)
        salt = fields["fuel_temperature"].values
        assert salt.min() > start.min() - 0.5 and salt.max() < start.max() + 0.5
        assert fields["mass_flow_rate"].values[0] <= module.mass_flow * 1.001
    assert fields["mass_flow_rate"].values[0] == pytest.approx(module.mass_flow, rel=0.01)


@pytest.mark.parametrize(
    "neutronics, thermal", [("point_kinetics_1d", "lumped_plant"), ("point_kinetics_drift", "loop_1d")]
)
def test_a_case_that_mixes_levels_names_the_field(tmp_path, neutronics, thermal):
    case = tmp_path / "mixed.toml"
    case.write_text(f'reactor = "msre"\n[modules]\nneutronics = "{neutronics}"\nthermal = "{thermal}"\n')
    with pytest.raises(ValueError, match="fuel_temperature.*level"):
        run_steady(case)
