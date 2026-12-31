"""Depletion with feed and removal, on a small chain with known answers."""

import numpy as np
import pytest

from minor.species.depletion import Chain, deplete

# U235 fissions into two products; Xx-135 decays to Cs135; U238 captures to Pu239 via decay
NAMES = ("I135", "Xe135", "Cs135", "U235", "U238", "Np239", "Pu239")
XE, IODINE, U5, U8 = 1.0e-4, 3.0e-5, "U235", "U238"
CHAIN = Chain(
    names=NAMES,
    decay={"I135": (IODINE, {"Xe135": 1.0}), "Xe135": (XE, {"Cs135": 1.0}), "Np239": (3e-6, {"Pu239": 1.0})},
    reactions=(("U235", "fission", None, 1.0), ("U238", "(n,gamma)", "Np239", 1.0)),
    yields={"U235": {"I135": 1.2, "Cs135": 0.8}},
    fission_q={"U235": 3.2e-11},
)
MICRO = {("U235", "fission"): 500e-28, ("U238", "(n,gamma)"): 10e-28}  # m^2
START = {U5: 1e26, U8: 2e26}


def test_decay_follows_bateman():
    t = 3e4
    r = deplete(CHAIN, MICRO, {"I135": 1e20}, power=0.0, duration=t)
    assert r.salt["I135"] == pytest.approx(1e20 * np.exp(-IODINE * t), rel=1e-10)
    xenon = 1e20 * IODINE / (XE - IODINE) * (np.exp(-IODINE * t) - np.exp(-XE * t))
    assert r.salt["Xe135"] == pytest.approx(xenon, rel=1e-10)
    assert sum(r.salt.values()) == pytest.approx(1e20, rel=1e-12)


def test_removal_takes_an_element_out_and_keeps_it_decaying():
    r = deplete(CHAIN, MICRO, {"I135": 1e20}, 0.0, 1e5, removal={"Xe": 1e-2})
    assert r.salt["Xe135"] < 0.01 * r.removed["Cs135"]
    assert r.removed["Xe135"] + r.removed["Cs135"] > 0.9e20
    total = sum(r.salt.values()) + sum(r.removed.values())
    assert total == pytest.approx(1e20, rel=1e-10)


def test_feed_and_removal_reach_equilibrium():
    r = deplete(CHAIN, MICRO, {}, 0.0, 1e6, feed={"Cs135": 1e15}, removal={"Cs": 1e-3})
    assert r.salt["Cs135"] == pytest.approx(1e15 / 1e-3, rel=1e-10)
    assert r.removed["Cs135"] == pytest.approx(1e15 * 1e6 - 1e18, rel=1e-10)


def test_balance_of_heavy_atoms_closes_at_power():
    feed = {U5: 1e18}
    r = deplete(CHAIN, MICRO, START, 1e7, 3e7, steps=30, feed=feed, removal={"Xe": 1e-4})
    heavy = sum(v for d in (r.salt, r.removed) for n, v in d.items() if n[:2] in ("U2", "Np", "Pu"))
    assert heavy + r.fissions + r.lost_heavy == pytest.approx(3e26 + 1e18 * 3e7, rel=1e-11)
    # the flux is constant within a step, so the power drifts a little with the composition
    assert r.fissions == pytest.approx(1e7 * 3e7 / 3.2e-11, rel=5e-3)
    assert r.salt["Pu239"] > 0


def test_a_step_of_years_stays_finite_and_not_negative():
    r = deplete(CHAIN, MICRO, START, 1e7, 3e8, steps=1)
    values = np.array([*r.salt.values(), *r.removed.values()])
    assert np.isfinite(values).all() and values.min() >= 0


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"amounts": {"Zz1": 1.0}}, "Zz1"),
        ({"feed": {"Zz1": 1.0}}, "Zz1"),
        ({"feed": {U5: -1.0}}, "feed"),
        ({"removal": {"Xe": -1.0}}, "removal"),
        ({"removal": {"Qq": 1.0}}, "Qq"),
        ({"power": -1.0}, "power"),
        ({"duration": 0.0}, "duration"),
        ({"amounts": {"I135": 1.0}, "power": 1.0}, "fissil"),
    ],
)
def test_bad_input_is_rejected(kwargs, match):
    args = {"amounts": START, "power": 0.0, "duration": 1.0} | kwargs
    with pytest.raises(ValueError, match=match):
        deplete(CHAIN, MICRO, **args)


@pytest.mark.parametrize(
    "micro, match",
    [
        ({("U-238", "(n,gamma)"): 1e-28}, "U-238"),
        ({("U235", "(n,xyz)"): 1e-28}, "xyz"),
        ({("U235", "fission"): -1e-28}, "cross section"),
        ({("U235", "fission"): float("nan")}, "cross section"),
    ],
)
def test_bad_cross_sections_are_rejected(micro, match):
    with pytest.raises(ValueError, match=match):
        deplete(CHAIN, micro, START, 0.0, 1.0)
