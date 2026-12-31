"""MSRE fuel salt depletion with ENDF/B-VII.1 data."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from minor.species.depletion import deplete
from minor.species.msre_depletion import load_chain, load_msre_micro, msre_inventory

CHAIN, MICRO, START = load_chain(), load_msre_micro(), msre_inventory()
DAY = 86400.0
KG_U235 = 235.044e-3 / 6.02214076e23  # kg per atom


def test_the_inventory_is_that_of_the_benchmark():
    assert START["U235"] * KG_U235 == pytest.approx(61.215 * 1.0, rel=0.25)


def test_burnup_uses_about_1_2_g_of_u235_per_megawatt_day():
    # 8 MW for 30 days; fission plus capture in U235 is about 1.25 g/MWd in a thermal reactor,
    # less by what the bred plutonium takes over
    r = deplete(CHAIN, MICRO, START, 8e6, 30 * DAY, steps=10)
    used = (START["U235"] - r.salt["U235"]) * KG_U235 * 1e3 / (8 * 30)
    assert 1.1 < used < 1.35
    assert r.salt["Pu239"] > 0 and r.salt["Xe135"] > 0 and r.salt["Cs137"] > 0
    heavy = sum(v for d in (r.salt, r.removed) for n, v in d.items() if n in CHAIN.heavy)
    start = sum(START.values())
    assert heavy + r.fissions + r.lost_heavy == pytest.approx(start, rel=1e-10)


def test_sparging_removes_xenon():
    kept = deplete(CHAIN, MICRO, START, 8e6, 5 * DAY, steps=5)
    sparged = deplete(CHAIN, MICRO, START, 8e6, 5 * DAY, steps=5, removal={"Xe": 1e-3, "Kr": 1e-3})
    assert sparged.salt["Xe135"] < 0.1 * kept.salt["Xe135"]
    assert sparged.removed["Cs135"] > 0 and np.isfinite(sparged.fissions)


def test_two_decay_modes_to_the_same_product_add_up():
    # Kr90 reaches Rb90 by two modes, 0.87 and 0.13
    assert CHAIN.decay["Kr90"][1]["Rb90"] == pytest.approx(1.0, abs=1e-6)


def test_recorded_comparison_with_openmc():
    path = Path(__file__).parents[1] / "validation" / "depletion" / "results.toml"
    r = tomllib.loads(path.read_text(encoding="utf-8"))
    for case in ("kept", "sparged"):
        for name, (_, _, difference) in r[case].items():
            assert abs(difference) < 1e-8, (case, name)


@pytest.mark.parametrize(
    "rate, days, steps", [(1e15, 30, 1), (1e15, 30, 5), (1e17, 30, 1), (3e17, 200, 20)]
)
def test_a_feed_at_power_keeps_the_balance(rate, days, steps):
    r = deplete(CHAIN, MICRO, START, 8e6, days * DAY, steps=steps, feed={"U235": rate})
    heavy = sum(v for d in (r.salt, r.removed) for n, v in d.items() if n in CHAIN.heavy)
    given = sum(START.values()) + rate * days * DAY
    assert heavy + r.fissions + r.lost_heavy == pytest.approx(given, rel=1e-9)
    assert 0 < r.salt["U235"] < START["U235"] + rate * days * DAY
