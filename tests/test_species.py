import numpy as np
import pytest

from minor.core.fields import Field
from minor.species.decay_heat import DecayHeat
from minor.species.xenon import TwoRegionXenon
from minor.testing import check_module_contract

P0 = 1e7


def power(module, value):
    return {"power": Field("power", [value], module.mesh)}


@pytest.mark.parametrize("module", [TwoRegionXenon("msre"), DecayHeat("msre")])
def test_species_modules_pass_the_contract(module):
    check_module_contract(module, power(module, P0), dt=10.0)


def worth(efficiency):
    module = TwoRegionXenon("msre", stripping_efficiency=efficiency)
    return module.solve_steady(power(module, P0))[1]["xenon_reactivity"].values[0]


def test_equilibrium_xenon_is_within_the_range_ornl_calculated():
    # ORNL-TM-730 table 7.1 at 50 % stripping: expected -0.7 %, range -1.2 to -0.5 %
    assert -0.012 < worth(0.5) < -0.005
    assert worth(0.25) < worth(0.5) < worth(1.0) < 0


def test_xenon_builds_up_after_shutdown():
    module = TwoRegionXenon("msre")
    state, fields = module.solve_steady(power(module, P0))
    start = fields["xenon_reactivity"].values[0]
    for _ in range(5 * 360):
        state, fields = module.advance(state, power(module, 0.0), 10.0)
    assert fields["xenon_reactivity"].values[0] < start


def test_decay_heat_before_and_after_shutdown():
    module = DecayHeat("msre")
    state, fields = module.solve_steady(power(module, P0))
    start = fields["decay_power"].values[0]
    assert start / P0 == pytest.approx(0.064, abs=0.002)
    assert fields["prompt_power"].values[0] + start == pytest.approx(P0)
    for _ in range(1000):
        state, fields = module.advance(state, power(module, 0.0), 0.1)
    # ENDF/B-VII.1 gives 3.0 % at 100 s
    assert fields["decay_power"].values[0] / P0 == pytest.approx(0.030, abs=0.002)
    assert fields["prompt_power"].values[0] == 0
    np.testing.assert_array_less(0, state["stored"])


@pytest.mark.parametrize("module", [TwoRegionXenon("msre"), DecayHeat("msre")])
def test_species_modules_reject_a_bad_time_step(module):
    state, _ = module.solve_steady(power(module, P0))
    with pytest.raises(ValueError, match="time step"):
        module.advance(state, power(module, P0), -1.0)
