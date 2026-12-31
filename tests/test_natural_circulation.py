import runpy

import numpy as np
import pytest

from minor.core.fields import Field, Mesh
from minor.data.loop import load_loop
from minor.species.decay_heat import ConstantAfterheat
from minor.species.xenon import TwoRegionXenon
from minor.testing import check_module_contract
from minor.thermal.loop_1d import Loop1D

ONE = Mesh("core", [1.0])
DESIGN = None


def inputs(power, pump, **extra):
    values = {"power": power, "pump_fraction": pump, **extra}
    return {name: Field(name, [value], ONE) for name, value in values.items()}


def inputs_of_power(power):
    return {"power": Field("power", [power], ONE)}


def flow(module, power, pump):
    _, fields = module.solve_steady(inputs(power, pump))
    return fields["mass_flow_rate"].values[0]


def test_the_loop_closes():
    loop = load_loop("msre")
    assert sum(part.rise for part in loop.parts) == pytest.approx(0, abs=1e-9)
    assert loop.pump_head == pytest.approx(48.5 * 0.3048, rel=1e-3)


def test_contract():
    check_module_contract(Loop1D("msre", flow="momentum"), inputs(1e6, 1.0))
    check_module_contract(Loop1D("msre", flow="momentum"), inputs(1e5, 0.0))


def test_the_pump_alone_gives_the_design_flow():
    module = Loop1D("msre", flow="momentum")
    # without power the salt cools to the coolant temperature and is thicker, hence the 2 %
    assert flow(module, 0.0, 1.0) == pytest.approx(module.mass_flow, rel=0.02)


def test_nothing_moves_without_heat_or_pump():
    module = Loop1D("msre", flow="momentum")
    assert flow(module, 0.0, 0.0) == 0.0
    state, _ = module.solve_steady(inputs(0.0, 0.0))
    _, fields = module.advance(state, inputs(0.0, 0.0), 10.0)
    assert fields["mass_flow_rate"].values[0] == 0.0


def test_uniform_salt_has_no_buoyancy():
    module = Loop1D("msre", flow="momentum")
    assert module.buoyancy(np.full(module.mesh.volumes.size, 900.0)) == pytest.approx(0, abs=1e-6)


def test_heat_alone_drives_flow_the_right_way():
    module = Loop1D("msre", flow="momentum")
    low, high = flow(module, 1e5, 0.0), flow(module, 2e5, 0.0)
    assert 0 < low < high < 0.2 * module.mass_flow


def test_flow_settles_on_the_steady_value_after_a_pump_stop():
    module = Loop1D("msre", flow="momentum")
    target = flow(module, 2e5, 0.0)
    state, _ = module.solve_steady(inputs(2e5, 1.0))
    for _ in range(600):
        state, fields = module.advance(state, inputs(2e5, 0.0), 5.0)
    assert fields["mass_flow_rate"].values[0] == pytest.approx(target, rel=0.02)


@pytest.mark.parametrize("bad", [-0.5, float("nan")])
def test_bad_pump_speed_is_refused(bad):
    with pytest.raises(ValueError, match="pump"):
        flow(Loop1D("msre", flow="momentum"), 1e5, bad)


def test_a_trickle_of_heat_still_circulates():
    # laminar friction puts the flow far below the turbulent law's; it is small, not reversed
    mesh = Mesh("core", [1.0])
    given = {"power": Field("power", [1.0], mesh),
             "pump_fraction": Field("pump_fraction", [0.0], mesh)}
    flow = Loop1D("msre", flow="momentum").solve_steady(given)[1]["mass_flow_rate"].values[0]
    assert 0 < flow < 0.05


@pytest.mark.parametrize("module", [ConstantAfterheat("msre_u233", 31e3)])
def test_afterheat_contract(module):
    check_module_contract(module, inputs_of_power(4.1e3))


def test_afterheat_stays_constant():
    module = ConstantAfterheat("msre_u233", 31e3)
    state, fields = module.solve_steady(inputs_of_power(4.1e3))
    assert fields["decay_power"].values[0] == 31e3
    _, fields = module.advance(state, inputs_of_power(1e6), 60.0)
    assert fields["decay_power"].values[0] == 31e3


@pytest.mark.parametrize("bad", [-1.0, float("nan")])
def test_bad_afterheat_is_refused(bad):
    with pytest.raises(ValueError, match="afterheat"):
        ConstantAfterheat("msre_u233", bad)


def test_xenon_history_starts_the_poison_of_the_earlier_power():
    before = TwoRegionXenon("msre_u233")
    _, old = before.solve_steady(inputs_of_power(8e6))
    module = TwoRegionXenon("msre_u233", history_power=8e6)
    state, start = module.solve_steady(inputs_of_power(4.1e3))
    worth = start["xenon_reactivity"].values[0]
    assert worth == old["xenon_reactivity"].values[0] < 0
    for _ in range(40):
        state, later = module.advance(state, inputs_of_power(4.1e3), 3600.0)
    assert abs(later["xenon_reactivity"].values[0]) < abs(worth)  # forty hours later


@pytest.mark.parametrize("bad", [-1.0, float("nan")])
def test_bad_xenon_history_is_refused(bad):
    with pytest.raises(ValueError, match="history"):
        TwoRegionXenon("msre_u233", history_power=bad)


def test_graphite_away_from_balance_at_the_start_moves_the_power():
    run = runpy.run_path("validation/msre_convection/run.py")["run"]
    base = run(duration=600)["power"][1]
    # the graphite coefficient is negative: colder graphite gives reactivity
    assert run(duration=600, graphite_offset=-2.0)["power"][1] > base
    assert run(duration=600, graphite_offset=2.0)["power"][1] < base


def test_xenon_after_a_rest_at_zero_power():
    worth = {}
    for hours in (0, 8, 100):
        module = TwoRegionXenon("msre_u233", history_power=5e6, history_rest=3600.0 * hours)
        _, fields = module.solve_steady(inputs_of_power(4.1e3))
        worth[hours] = fields["xenon_reactivity"].values[0]
    assert worth[8] < 0 and worth[100] > worth[0]  # nearly gone after four days
    assert abs(worth[100]) < 0.1 * abs(worth[0])


def test_a_rest_without_history_is_refused():
    with pytest.raises(ValueError, match="history"):
        TwoRegionXenon("msre_u233", history_rest=3600.0)


def test_a_rest_without_a_xenon_history_is_refused():
    run = runpy.run_path("validation/msre_convection/run.py")["run"]
    with pytest.raises(ValueError, match="history"):
        run(duration=600, xenon_rest=3600.0)
