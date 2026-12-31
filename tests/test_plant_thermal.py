import math
import warnings

import numpy as np
import pytest

from minor.core.fields import Field, Mesh
from minor.coupling.plant import first_guess, msre_thermal, msre_with_coolant
from minor.data.salt import SaltRangeWarning
from minor.testing import check_module_contract
from minor.thermal.loop_1d import Loop1D

ONE = Mesh("core", [1.0])


def given(**values):
    return {name: Field(name, [value], ONE) for name, value in values.items()}


def test_the_msre_comes_out_as_in_loop_1d():
    old = Loop1D("msre").solve_steady(given(power=1e7))[1]
    module = msre_thermal()
    new = module.solve_steady(given(power=1e7))[1]
    for name in ("fuel_temperature", "graphite_temperature"):
        for end in (0, -1) if name == "graphite_temperature" else (-1,):
            assert new[name].values[end] == pytest.approx(old[name].values[end], abs=0.1)
        assert new[name].values.max() == pytest.approx(old[name].values.max(), abs=0.1)


def test_natural_circulation_of_the_msre_as_in_loop_1d(monkeypatch):
    old = Loop1D("msre", flow="momentum").solve_steady(given(power=1e5, pump_fraction=0.0))[1]
    old = old["mass_flow_rate"].values[0]
    module = msre_thermal()
    net, by_pipe = module.fuel, module.fuel.losses

    def flow():
        fields = module.solve_steady(given(power=1e5, pump_drive=0.0))[1]
        return fields["mass_flow_rate"].values[0]

    # the network takes the viscosity of each pipe, 1 % more resistance in the cold exchanger
    assert flow() == pytest.approx(0.9906 * old, rel=1e-3)
    monkeypatch.setattr(net, "losses", lambda flows, t, openings=None: by_pipe(
        flows, np.full_like(t, np.average(t, weights=net.volumes)), openings))
    assert flow() == pytest.approx(old, rel=1e-4)


def test_contract():
    check_module_contract(msre_thermal(), given(power=1e7))
    check_module_contract(msre_thermal(), given(power=1e5, pump_drive=0.0), atol=1e-6)


def test_energy_closes_over_a_transient():
    module = msre_thermal()
    state, _ = module.solve_steady(given(power=1e7))
    start, ledger = module.capacity @ state["temperature"], []
    for power, drive in ((1e7, 0.0), (2e6, 0.0), (5e6, 1.0)):
        state, _ = module.advance(state, given(power=power, pump_drive=drive), 20.0, ledger)
    made, taken = np.sum(ledger, axis=0)
    stored = module.capacity @ state["temperature"] - start
    assert abs(stored - made + taken) < 1e-9 * made


def test_values_that_fit_no_pump_or_sink_are_refused():
    module = msre_thermal(cells=100)
    two = Mesh("two", [1.0, 1.0])
    for name in ("pump_drive", "sink_fraction"):
        bad = given(power=1e7) | {name: Field(name, [1.0, 1.0], two)}
        with pytest.raises(ValueError, match=name):
            module.solve_steady(bad)
    with pytest.raises(ValueError, match="heat sink"):
        module.solve_steady(given(power=1e7, sink_fraction=0.0))


@pytest.fixture(scope="module")
def msre_both():
    """MSRE at 10 MW with its coolant loop, the coolant in the tubes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SaltRangeWarning)
        thermal = msre_with_coolant(cells=100)
        return thermal, first_guess(thermal, 1e7)


def test_coolant_loop_of_the_msre_holds_the_reported_salt(msre_both):
    thermal, _ = msre_both
    assert thermal.coolant.volumes.sum() == pytest.approx(44 * 0.0283168, rel=1e-4)  # 44 ft^3
    # length and volume of the pipes come from pressure and salt; together they give the bore
    line = thermal.coolant.pipes[1]
    assert math.sqrt(4 * line.volume / line.length / math.pi) == pytest.approx(0.1282, rel=0.05)


def test_coolant_of_the_msre_takes_the_power_at_its_design_flow(msre_both):
    thermal, fields = msre_both
    salt, cells = fields["coolant_temperature"].values, thermal.coolant.cells
    state = thermal.solve_steady({"power": fields["power"]})[0]
    flow = thermal.coolant.flows(state["coolant_loops"])[0]
    assert flow == pytest.approx(thermal.coolant.pipes[0].design_flow, rel=0.01)
    rise = salt[cells["tubes"].stop - 1] - salt[cells["tubes"].start - 1]
    assert flow * thermal.coolant.salt.heat_capacity(850.0) * rise == pytest.approx(1e7, rel=1e-3)
    assert salt[cells["tubes"]].mean() == pytest.approx((866.48 + 824.82) / 2, abs=3)


def test_exchanger_of_the_msre_comes_close_to_the_measured_coefficient(msre_both):
    """ORNL-TM-3002, p. 24: 3725 W/(m^2 K) if the power was 8.0 MW, 3373 if it was 7.34 MW."""
    thermal, fields = msre_both
    fuel, coolant = fields["fuel_temperature"].values, fields["coolant_temperature"].values
    hot, cold = thermal.fuel.cells["heat_exchanger"], thermal.coolant.cells["tubes"]
    ends = (fuel[hot.start - 1] - coolant[cold.stop - 1], fuel[hot.stop - 1] - coolant[cold.start - 1])
    mean = (ends[0] - ends[1]) / math.log(ends[0] / ends[1])
    hx = thermal.joints[0][0].exchanger
    assert 1e7 / mean / hx.area / hx.correction == pytest.approx(3550, rel=0.08)
