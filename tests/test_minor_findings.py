"""The smaller findings of the L1 reviews."""

from pathlib import Path

import numpy as np
import pytest

from minor.components.loop import loop_mesh, march
from minor.core.fields import Field, Mesh
from minor.data.loop import load_loop, parse_loop
from minor.neutronics.point_kinetics_1d import PointKinetics1D
from minor.species.xenon import TwoRegionXenon
from minor.thermal.loop_1d import Loop1D
from minor.transient import run_transient

ROOT = Path(__file__).parents[1]
ONE = Mesh("core", [1.0])
LOOP_TOML = (ROOT / "minor/data/loops/msre.toml").read_text()


def inputs(**values):
    return {name: Field(name, [value], ONE) for name, value in values.items()}


def test_a_loop_file_must_start_at_the_core_with_unique_names():
    with pytest.raises(ValueError, match="twice"):
        parse_loop(LOOP_TOML.replace('name = "pump"', 'name = "core"'))
    head, first, second, *rest = LOOP_TOML.split("[[parts]]")
    swapped = "[[parts]]".join([head, second.rstrip() + "\n\n", first, *rest])
    with pytest.raises(ValueError, match="core"):
        parse_loop(swapped)


def test_too_coarse_a_mesh_and_a_negative_duration_are_refused():
    with pytest.raises(ValueError, match="cells"):
        loop_mesh(load_loop("msre"), 50)
    with pytest.raises(ValueError, match="duration"):
        march(np.ones(10), 1.0, -1.0)


@pytest.mark.parametrize("dt, step", [(5.0, 1e-3), (1.0, 4e-3)])
def test_a_long_step_at_l1_converges(dt, step):
    series = run_transient(ROOT / "cases/msre_loop.toml", 2 * dt, dt, reactivity=lambda t: step)
    assert np.all(np.isfinite(series["power"])) and series["power"][-1] > 1e7


def test_the_rod_gives_back_what_is_inserted_while_power_is_held():
    module = PointKinetics1D("msre", hold_power=True)
    values = inputs(fuel_temperature=module.inlet, graphite_temperature=module.inlet)
    state, first = module.solve_steady(values)
    _, after = module.advance(state, {**values, **inputs(inserted_reactivity=1e-3)}, 1.0)
    change = after["reactivity"].values[0] - first["reactivity"].values[0]
    assert change == pytest.approx(-1e-3, rel=1e-6)


def test_the_pump_is_the_control_of_a_momentum_case():
    case = ROOT / "cases/msre_convection.toml"
    with pytest.raises(ValueError, match="pump"):
        run_transient(case, 1.0, 1.0, flow=lambda t: 0.5)
    series = run_transient(case, 2.0, 1.0, pump=lambda t: 0.5)
    assert series["mass_flow_rate"][-1] > 10 * series["mass_flow_rate"][0]
    with pytest.raises(ValueError, match="pump"):
        run_transient(ROOT / "cases/msre_loop.toml", 1.0, 1.0, pump=lambda t: 0.5)


def test_xenon_stripping_follows_the_computed_flow():
    module = TwoRegionXenon("msre")
    design = module.design_flow
    at_rest = module.solve_steady(inputs(power=1e5, mass_flow_rate=0.0))[1]
    off = module.solve_steady(inputs(power=1e5, flow_fraction=0.0))[1]
    full = module.solve_steady(inputs(power=1e5, mass_flow_rate=design, flow_fraction=0.0))[1]
    worth = lambda fields: fields["xenon_reactivity"].values[0]  # noqa: E731
    assert worth(at_rest) == pytest.approx(worth(off))
    assert worth(full) == pytest.approx(worth(module.solve_steady(inputs(power=1e5))[1]))


def test_a_loop_at_rest_without_heat_is_really_steady():
    module = Loop1D("msre", flow="momentum")
    values = inputs(power=0.0, pump_fraction=0.0)
    state, first = module.solve_steady(values)
    for _ in range(3):
        state, fields = module.advance(state, values, 10.0)
    np.testing.assert_allclose(
        fields["fuel_temperature"].values, first["fuel_temperature"].values, rtol=1e-12
    )
