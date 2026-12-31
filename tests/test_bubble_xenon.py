"""Three-region xenon: salt, circulating helium bubbles and graphite (experimental)."""

import numpy as np
import pytest

from minor.core.fields import Field
from minor.species import xenon_bubbles
from minor.species.xenon import TwoRegionXenon
from minor.species.xenon_bubbles import BubbleXenon
from minor.testing import check_module_contract

P0 = 7.5e6


def power(module, value=P0):
    return {"power": Field("power", [value], module.mesh)}


def steady(**options):
    module = BubbleXenon("msre", **options)
    state, fields = module.solve_steady(power(module))
    return module, state, fields["xenon_reactivity"].values[0]


def test_it_is_a_module():
    module = BubbleXenon("msre")
    check_module_contract(module, power(module), dt=10.0)


def test_without_bubbles_it_is_the_two_region_model(monkeypatch):
    # apart from the burnup and worth of xenon in salt, which the report gives for this model
    monkeypatch.setattr(xenon_bubbles, "SALT_WORTH", 1.0)
    two = TwoRegionXenon("msre")
    module = BubbleXenon("msre", void_fraction=0.0)
    two.salt_burnout = module.salt_burnout
    expected = two.solve_steady(power(two))[1]["xenon_reactivity"].values[0]
    state, fields = module.solve_steady(power(module))
    worth = fields["xenon_reactivity"].values[0]
    assert worth == pytest.approx(expected, rel=1e-12)
    assert state["bubbles"] == pytest.approx(0.0)


def test_bubbles_and_their_stripping_lower_the_poisoning():
    none, some, more = (steady(void_fraction=v)[2] for v in (0.0, 0.001, 0.003))
    assert none < some < more < 0  # less negative with more bubbles
    stripped = steady(void_fraction=0.001, bubble_stripping=1.0)[2]
    assert some < stripped < 0


def test_bubbles_hold_most_of_the_xenon_as_ornl_4069_says():
    # p. 53: at a void of 0.01 in equilibrium about 98 % of the xenon is in the bubbles
    _, state, _ = steady(void_fraction=0.01, bubble_stripping=0.0, bubble_transfer=1.0,
                         stripping_efficiency=0.0)
    share = state["bubbles"] / (state["bubbles"] + state["salt"])
    assert share == pytest.approx(0.98, abs=0.003)


def test_a_transient_ends_at_the_steady_state():
    module, target, _ = steady()
    state, _ = module.solve_steady(power(module, 0.0))
    for _ in range(600):
        state, _ = module.advance(state, power(module), 1000.0)
    for name in ("iodine", "salt", "bubbles", "graphite"):
        assert state[name] == pytest.approx(target[name], rel=1e-4), name


@pytest.mark.parametrize(
    "options",
    [{"void_fraction": -0.01}, {"void_fraction": 0.5}, {"bubble_diameter": 0.0},
     {"bubble_stripping": 1.5}, {"bubble_transfer": np.nan}, {"solubility": 0.0}],
)
def test_bad_bubble_data_is_rejected(options):
    with pytest.raises(ValueError):
        BubbleXenon("msre", **options)


@pytest.mark.parametrize("void, percent", [(0.0, 1.40), (0.0025, 0.50), (0.005, 0.36), (0.01, 0.27)])
def test_poisoning_with_bubbles_follows_the_report(void, percent):
    # ORNL-4069 figure 21, read to about 0.03; the factors for salt come from its case at no void
    module = BubbleXenon("msre", stripping_efficiency=0.12, void_fraction=void)
    power = {"power": Field("power", [7.5e6], module.mesh)}
    worth = module.solve_steady(power)[1]["xenon_reactivity"].values[0]
    assert 100 * worth / -0.752 == pytest.approx(percent, abs=0.035)
