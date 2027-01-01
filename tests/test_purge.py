"""The comparison of purge rates: amounts, cost and the rule for the choice."""

import sys
import tomllib
from pathlib import Path

import pytest

STUDIES = Path(__file__).parent.parent / "studies"
sys.path.insert(0, str(STUDIES / "minor_smr_burnup"))
import purge  # noqa: E402


def row(fed, gone):
    return {"uranium_fed": fed, "salt_discarded": gone}


def test_uranium_costs_what_ore_and_work_add_up_to():
    # 41.43 kg of ore and 37.5 kg of separative work for a kg of 19.75 % at tails of 0.25 %
    ore = (0.1975 - 0.0025) / (0.00711 - 0.0025)
    work = (purge.price_of_uranium(0.1975) - ore * purge.ORE) / purge.WORK
    assert ore == pytest.approx(42.3, abs=0.1)
    assert 39 < work < 43
    assert purge.price_of_uranium(purge.NATURAL) == pytest.approx(purge.ORE)


def test_the_discarded_salt_is_that_of_the_waste_study():
    waste = tomllib.loads((STUDIES / "minor_smr_integral" / "waste.toml").read_text(encoding="utf-8"))["amounts"]
    found = purge.amounts(purge.read(purge.HERE / "long_life_purge5_vessel3.toml"), 5, waste["filling_m3"], 5974.8)
    assert found["salt_discarded"] == pytest.approx(waste["volume_m3"], rel=1e-4)
    assert found["uranium_fed"] == pytest.approx(waste["uranium_fed_kg"], rel=1e-4)


def test_a_rate_is_dropped_only_if_it_is_worse_in_both_and_by_more_than_chance():
    rows = {5: row(150, 50), 10: row(130, 80), 15: row(140, 110), 20: row(129, 140)}
    assert purge.dropped(rows, 2) == {15}
    assert purge.dropped(rows, 12) == set()


def test_two_rates_cost_the_same_at_the_price_found():
    rows, cost = {5: row(150, 50), 10: row(130, 80)}, {5: 900.0, 10: 300.0}
    price = purge.same_cost(rows, cost, 5, 10)
    assert cost[5] + 50 * price == pytest.approx(cost[10] + 80 * price)


@pytest.mark.parametrize("change, missed", [({"years": 7.5}, "H1"), ({"keff_at_the_end": 1.045}, "H1"), ({"trifluorides": 0.008}, "H2"),
                                            ({"total_coefficient_two_errors_up": 1e-6}, "H3"), ({"plutonium": 250.0}, "H4")])
def test_each_target_can_be_missed(change, missed):
    good = {"years": 30, "keff_at_the_end": 1.05, "keff_aim": 1.0504, "trifluorides": 0.001, "total_coefficient_two_errors_up": -1e-5, "plutonium": 60.0}
    assert all(purge.met(good).values())
    assert [t for t, ok in purge.met(good | change).items() if not ok] == [missed]


def test_runs_with_more_neutrons_replace_the_coarse_ones():
    row = {"years": 30, "keff_at_the_end": 1.044, "keff_error": 0.002, "total_coefficient_two_errors_up": 4e-6, "salt_coefficient_two_errors_up": 3e-5}
    cases = [{"year": y, "salt_coefficient": [-2e-5, 3e-6], "total_coefficient": [t, 3e-6], "cold_keff": [1.0 + y / 1000, 5e-4]} for y, t in ((0.0, -9e-5), (30.0, -3e-5))]
    found = purge.finer(row, cases)
    assert found["keff_at_the_end"] == 1.03 and found["keff_error"] == 5e-4
    assert found["total_coefficient_two_errors_up"] == pytest.approx(-2.4e-5)
    assert purge.finer(row, []) == row
