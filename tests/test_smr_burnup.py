"""Fuel salt of MINOR-SMR while it burns: volume, feed, removal and reactivity balance."""

import numpy as np
import pytest

from minor.adapters.openmc_msre import load_spec
from minor.adapters.openmc_smr import enriched
from minor.design import burnup
from minor.design.burnup import (
    BARN,
    NoFeed,
    Rates,
    advance,
    carrier_of,
    expected_miss,
    fuel_data,
    keff,
    mole_fractions,
    salt_volume,
    start_salt,
    that_matter,
)
from minor.species.msre_depletion import load_chain, load_msre_micro

VOLUME = 12.0  # m^3
YEAR = 365.25 * 86400
CHAIN = load_chain()
NU = {"U235": 2.43, "U238": 2.6, "Pu239": 2.87, "Pu241": 2.93}
# this salt holds more U-238 than that of the MSRE and shields it better
MICRO = load_msre_micro() | {("U238", "(n,gamma)"): 3.0 * BARN}


MICRO[("Li6", "(n,t)")] = 100 * BARN


def two_groups(k, salt):
    """Half of the flux thermal; fission and capture mostly there, but not that of U-238."""
    def share(name):
        return 0.4 if name == "U238" else 0.9

    thermal = {n: 2 * share(n[0]) * v for n, v in MICRO.items()}
    epithermal = {n: 2 * (1 - share(n[0])) * v for n, v in MICRO.items()}
    return Rates.balanced(k, salt, thermal, epithermal, NU, ratio=1.0, thermal_share=0.8)


@pytest.fixture(scope="module")
def salt():
    return start_salt(enriched(load_spec(), 0.07), VOLUME)


@pytest.fixture(scope="module")
def rates(salt):
    return two_groups(1.05, salt)


def test_start_salt_is_the_specified_one(salt):
    uranium = salt["U235"] + salt["U238"]
    assert salt["U235"] / uranium == pytest.approx(0.07, rel=0.02)  # by mass
    parts = mole_fractions(salt)
    assert sum(parts.values()) == pytest.approx(1)
    assert parts["LiF"] == pytest.approx(0.65, abs=0.01)
    assert parts["BeF2"] == pytest.approx(0.29, abs=0.01)
    # additive volumes lie up to 2 % above measured ones, ORNL-TM-4308 table 3
    assert salt_volume(salt, 911.0) == pytest.approx(VOLUME, rel=0.05)


def test_rates_give_back_the_keff_of_transport(salt, rates):
    assert keff(salt, rates) == pytest.approx(1.05)
    more = salt | {"U235": 1.1 * salt["U235"]}
    assert keff(more, rates) > 1.05


def test_feed_without_power_leaves_the_volume(salt, rates):
    # any aim above the present keff needs feed; the salt that the feed displaces goes to storage
    step = advance(CHAIN, salt, rates, 0.0, YEAR, 1.10)
    assert step.feed > 0
    assert salt_volume(step.salt, 911.0) == pytest.approx(salt_volume(salt, 911.0), rel=2e-3)
    out = step.discarded["U235"] + step.discarded["U238"]
    before = salt["U235"] + salt["U238"]
    after = step.salt["U235"] + step.salt["U238"]
    assert after + out == pytest.approx(before + step.feed * YEAR, rel=1e-6)


def test_feed_holds_keff_at_power(salt, rates):
    step = advance(CHAIN, salt, rates, 2e8, YEAR / 2, 1.05)
    assert keff(step.salt, rates) == pytest.approx(1.05, abs=2e-5)
    assert step.keff == pytest.approx(1.05, abs=2e-5)
    without = advance(CHAIN, salt, rates, 2e8, YEAR / 2, 0.0)
    assert without.feed == 0 and without.keff < 1.0
    # 193 to 200 MeV per fission in the chain
    assert 2e8 * YEAR / 2 / step.fissions / 1.602e-13 == pytest.approx(196, abs=4)


def test_no_feed_while_reactivity_is_in_excess(salt, rates):
    step = advance(CHAIN, salt, rates, 2e8, 86400.0, 1.0)
    assert step.feed == 0 and step.keff > 1.0


def test_gases_and_metals_leave_and_lanthanides_stay(salt, rates):
    step = advance(CHAIN, salt, rates, 2e8, YEAR, 1.05)
    kept = {}
    for name, amount in step.salt.items():
        kept[name[:2]] = kept.get(name[:2], 0) + amount
    assert kept["Xe"] < 1e-3 * kept["Nd"]
    assert kept["Mo"] < 1e-2 * kept["Nd"]
    # xenon gone to the off-gas becomes caesium there, not in the salt
    assert step.salt["Cs137"] < 0.5 * step.removed["Cs137"]
    parts = mole_fractions(step.salt)
    assert 0 < parts["trifluorides"] < fuel_data()["trifluoride_limit"]


def test_lithium_6_burns_towards_what_beryllium_makes(salt, rates):
    now = salt
    for _ in range(3):
        step = advance(CHAIN, now, rates, 2e8, YEAR, 1.05)
        assert step.salt["Li6"] < now["Li6"]
        now = step.salt
    lasting = now["Be9"] * MICRO["Be9", "(n,a)"] / (100 * BARN)
    assert lasting < now["Li6"] < 0.5 * salt["Li6"]


def test_impossible_aim_is_refused(salt, rates):
    with pytest.raises(NoFeed, match="no feed"):
        advance(CHAIN, salt, rates, 2e8, YEAR / 2, 3.0)


def test_bad_input_is_not_taken_for_a_lack_of_feed(salt, rates):
    with pytest.raises(ValueError, match="carrier") as caught:
        advance(CHAIN, salt, rates, 2e8, YEAR / 2, 1.05, purge=0.1 / YEAR)
    assert not isinstance(caught.value, NoFeed)


def test_scan_finds_the_feed_that_broyden_finds(salt, rates, monkeypatch):
    usual = advance(CHAIN, salt, rates, 2e8, YEAR / 2, 1.05)
    monkeypatch.setattr(burnup, "_fed", lambda *_: None)
    scanned = advance(CHAIN, salt, rates, 2e8, YEAR / 2, 1.05)
    assert usual.feed > 0
    assert scanned.feed == pytest.approx(usual.feed, rel=1e-3)
    assert scanned.keff == pytest.approx(1.05, abs=1e-5)


def test_feed_is_found_up_to_the_highest_keff(salt, rates):
    with pytest.raises(NoFeed) as caught:
        advance(CHAIN, salt, rates, 2e8, YEAR / 2, 3.0)
    aim = float(str(caught.value).split()[-1]) - 2e-4
    assert advance(CHAIN, salt, rates, 2e8, YEAR / 2, aim).keff == pytest.approx(aim, abs=2e-5)


def test_miss_grows_with_the_step_only_up_to_its_size():
    assert expected_miss(1.045, 1.050, 0.5, 1.0) == pytest.approx(-0.0025)
    assert expected_miss(1.045, 1.050, 2.0, 1.0) == pytest.approx(-0.005)


def test_salt_that_takes_too_many_neutrons_is_refused(salt):
    with pytest.raises(ValueError, match="more neutrons"):
        two_groups(1.5, salt)


def test_more_fuel_takes_thermal_flux_away(salt, rates):
    more = salt | {"U235": 1.1 * salt["U235"]}
    assert rates.ratio(salt) == pytest.approx(1.0)
    # what slows down stays, so the flux falls as the thermal absorption rises
    added = 0.1 * salt["U235"] * sum(rates.thermal["U235", r] for r in ("fission", "(n,gamma)"))
    assert rates.ratio(more) == pytest.approx(rates.slowing / (rates.slowing + added), rel=1e-3)
    one = rates.micro(rates.ratio(salt))
    assert one["U235", "fission"] == pytest.approx(MICRO["U235", "fission"])
    assert rates.micro(rates.ratio(more))["U235", "fission"] < one["U235", "fission"]
    # and the added fuel is worth less than with the spectrum held
    held = Rates(one, one, rates.nu, 0.0, (0.0, rates.neutrons(salt)[2]))
    assert keff(salt, held) == pytest.approx(1.05)
    assert 1.05 < keff(more, rates) < keff(more, held)


def test_carrier_is_the_salt_without_uranium(salt):
    carrier = carrier_of(salt)
    assert not {"U235", "U238"} & set(carrier)
    assert salt_volume(carrier, 911.0) == pytest.approx(salt_volume(salt, 911.0))
    charge = {"Li6": 1, "Li7": 1, "Be9": 2} | {n: 4 for n in carrier if n.startswith("Zr")}
    assert carrier["F19"] == pytest.approx(sum(carrier[n] * q for n, q in charge.items()), rel=0.01)


def test_purge_thins_the_salt_and_leaves_its_volume(salt, rates):
    purge = 0.2 / YEAR
    step = advance(CHAIN, salt, rates, 0.0, 2 * YEAR, 0.0, purge=purge, carrier=carrier_of(salt))
    for name in ("U235", "U238"):
        assert step.salt[name] == pytest.approx(salt[name] * np.exp(-0.4), rel=1e-3)
    assert salt_volume(step.salt, 911.0) == pytest.approx(salt_volume(salt, 911.0), rel=2e-3)
    assert step.salt["Li6"] == pytest.approx(salt["Li6"], rel=0.02)


def test_purge_lowers_the_uranium_and_costs_fuel(salt, rates):
    kept = advance(CHAIN, salt, rates, 2e8, YEAR, 1.05)
    purged = advance(CHAIN, salt, rates, 2e8, YEAR, 1.05, purge=0.3 / YEAR, carrier=carrier_of(salt))
    assert purged.feed > kept.feed
    assert purged.salt["U238"] < kept.salt["U238"]
    assert purged.discarded["U235"] > kept.discarded["U235"]


def test_only_strong_absorbers_need_cross_sections(salt):
    burnt = salt | {"Sm149": 1e22, "Nd143": 1e24, "Rb87": 1e20}
    names = that_matter([burnt], MICRO)
    assert {"U235", "Pu239", "Sm149", "Nd143", "F19"} <= set(names)
    assert "Rb87" not in names


def test_volumes_follow_the_source():
    data = fuel_data()
    assert data["molar_volume"](823.15)["UF4"] == pytest.approx(45.1)
    assert np.isclose(data["molar_volume"](898.15)["LiF"], (13.24 + 13.77) / 2)
