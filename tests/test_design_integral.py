"""MINOR-SMR in one vessel: coil, air cooling, drain tank and the limits of the layout."""

import math
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from minor.data.salt import load_salt
from minor.design.coil import Coil, coil_friction
from minor.design.cooler import AIR, NITROGEN, Cooler
from minor.design.drain import Thimbles, cool_down, drain_time, fluorine_stays, hold
from minor.design.integral import (
    RAYS,
    _exponential_integral_2,
    afterheat,
    build,
    load_choices,
    shield,
    work_out,
)
from minor.design.reference import HASTELLOY
from minor.thermal.friction import pipe

pytestmark = pytest.mark.filterwarnings("ignore::minor.data.salt.SaltRangeWarning")
TUBES = Thimbles(200, 0.13, 0.004, 0.078, 2.4, 35.0, 313.15, 6.0, 0.8, HASTELLOY)

RESULTS = Path(__file__).parents[1] / "studies" / "minor_smr_integral"


@pytest.fixture(scope="module")
def found():
    return build()


def test_every_limit_is_met(found):
    for name, (value, limit) in found["checks"].items():
        assert value <= limit, name


def test_modules_carry_the_whole_power(found):
    from minor.design.circuit import streams
    from minor.design.reference import load_circuit
    from minor.design.smr import load_limits

    fuel, _ = streams(replace(load_circuit(), loops=6), load_limits())
    heat = fuel.mass_flow * fuel.salt.heat_capacity(894.0) * abs(fuel.outlet - fuel.inlet)
    assert 6 * heat == pytest.approx(273e6, rel=0.01)


def test_wound_tubes_lose_more_than_straight_ones():
    assert coil_friction(5000.0, 1e-9) == pytest.approx(pipe(5000.0), rel=0.02)
    assert coil_friction(5000.0, 0.02) > pipe(5000.0)


def test_coil_holds_the_tubes_that_it_counts(found):
    coil: Coil = found["coil"]
    # every column is as high as the coil: rows of tubes times the length of one turn
    wound = sum(coil.height / coil.along * math.pi * d for d in coil.diameters)
    assert wound == pytest.approx(coil.tubes * coil.length, rel=0.1)
    assert coil.shell > max(coil.diameters)


def test_exponential_integral():
    assert _exponential_integral_2(1.0) == pytest.approx(0.1484955, rel=1e-5)
    assert _exponential_integral_2(5.0) == pytest.approx(9.96469e-4, rel=1e-5)


def test_shield_grows_with_the_source_and_shrinks_with_heavy_concrete():
    weak, strong = shield(1.0, 1.05, 50, 8, 5e-6), shield(10.0, 1.05, 50, 8, 5e-6)
    heavy = shield(1.0, 1.05, 50, 8, 5e-6, 3500 / 2300)
    assert set(weak) == set(RAYS) and all(strong[k] > weak[k] for k in weak)
    assert heavy["gamma_6"] < weak["gamma_6"] and heavy["neutron"] == weak["neutron"]


def test_tank_gives_to_the_air_what_the_salt_loses():
    salt, state = load_salt("msre_fuel"), TUBES.remove(load_salt("msre_fuel"), 1000.0)
    assert state["heat"] == pytest.approx(state["flow"] * 1010.0 * (state["outlet"] - 313.15), rel=0.01)
    assert 313.15 < state["outlet"] < state["wall"] < 1000.0
    assert TUBES.remove(salt, 900.0)["heat"] < state["heat"] < replace(TUBES, draft=50.0).remove(salt, 1000.0)["heat"]


COOLER = Cooler(480, 0.01, 2.0, 3.5, 313.15, 10.0, 6.0, 5.09)


def test_cooler_gives_the_air_what_the_gas_loses():
    state = COOLER.cool(700.0, 7.0)
    assert state["heat"] == pytest.approx(7.0 * NITROGEN.heat_capacity * (700.0 - state["gas_outlet"]), rel=1e-6)
    assert state["heat"] == pytest.approx(state["air_flow"] * AIR.heat_capacity * (state["air_outlet"] - 313.15), rel=1e-4)
    assert 313.15 < state["gas_outlet"] < 700.0 and 313.15 < state["air_outlet"] < 700.0
    assert COOLER.reynolds(NITROGEN, 9.0, 330.0) < 2000 and COOLER.reynolds(AIR, state["air_flow"], 313.15) < 2000


def test_a_very_large_cooler_brings_the_closed_tank_back_to_the_open_one():
    salt, wide = load_salt("msre_fuel"), Cooler(100000, 0.01, 2.0, 3.5, 313.15, 50.0, 1.0, 500.0, AIR)
    closed, opened = replace(TUBES, cooler=wide).remove(salt, 1000.0), TUBES.remove(salt, 1000.0)
    assert closed["heat"] == pytest.approx(opened["heat"], rel=0.01)
    assert replace(TUBES, cooler=COOLER).remove(salt, 1000.0)["heat"] < opened["heat"]


def test_with_one_cooler_lost_the_drain_tank_still_keeps_its_limit():
    choices = load_choices()
    choices["air"] = choices["air"] | {"stacks": 1}
    checks = work_out(choices)["checks"]
    assert checks["tank_temperature"][0] < checks["tank_temperature"][1]
    assert checks["concrete_warm"][0] > checks["concrete_warm"][1]  # the concrete gets too warm in operation


def test_tank_without_afterheat_only_cools():
    salt = load_salt("msre_fuel")
    found = cool_down(TUBES, salt, 5e4, 950.0, lambda t: 0.0, 0.0, days=0.2)
    assert found["peak"] == 950.0 and found["liquidus_time"] is not None


@pytest.mark.parametrize("opening", [1.0, 0.1, 0.02, 0.005])
def test_gas_takes_what_the_salt_gives_at_every_opening(opening):
    tubes = replace(TUBES, cooler=COOLER).held(opening)
    state = tubes.remove(load_salt("msre_fuel"), 800.0)
    assert state["heat"] == pytest.approx(state["flow"] * NITROGEN.heat_capacity * (state["outlet"] - state["inlet"]), rel=0.01)
    assert state["outlet"] <= state["wall"] + 1e-6


def test_damper_opens_when_the_gas_is_hot_and_shuts_when_it_is_cold():
    salt, tubes = load_salt("msre_fuel"), replace(TUBES, cooler=COOLER)
    damped = replace(tubes, damper=(690.0, 740.0, 0.05))
    assert damped.remove(salt, 1100.0)["heat"] == pytest.approx(tubes.remove(salt, 1100.0)["heat"], rel=0.01)
    cold = damped.remove(salt, 690.0)
    assert cold["opening"] == pytest.approx(0.05, abs=1e-3) and cold["heat"] < 0.2 * tubes.remove(salt, 690.0)["heat"]
    middle = damped.remove(salt, 800.0)
    assert middle["opening"] == pytest.approx(0.05 + 0.95 * (middle["outlet"] - 690) / 50, abs=0.01)


def test_salt_without_cooling_melts_and_freezes_with_the_heat_that_it_takes():
    salt, tubes, days = load_salt("msre_fuel"), replace(TUBES, cooler=COOLER), 86400.0
    found = hold([(1.0, tubes)], salt, 5e4, 720.0, lambda t: 0.0, 600.0, 2 * days, spacing=50.0)
    freezing = 5e4 * salt.fusion / tubes.remove(salt, salt.liquidus)["heat"]
    assert found["freezes"] < found["frozen"] and found["frozen"] - found["freezes"] == pytest.approx(freezing, rel=0.05)
    assert found["trace"][-1][1] < salt.liquidus and found["trace"][-1][4] == 0.0
    # and warm again from the solid
    warm = hold([(1.0, tubes)], salt, 5e4, 700.0, lambda t: 2e7, 600.0, 3600.0, spacing=50.0)
    gained = (2e7 * 3000 - 5e4 * (salt.fusion + salt.heat_capacity(800) * (warm["trace"][-1][1] - 700.0))) / 2e7 / 3000
    assert warm["trace"][-1][4] == 1.0 and 0 < gained < 0.2  # the rest went into the gas


def test_fluorine_law_gives_the_temperatures_of_the_report():
    # MSRE, January 1971: 737 W in 4650 kg of 43.7 g/mol, 173 F
    assert fluorine_stays(737 / (4650 / 0.0437)) == pytest.approx((173 + 459.67) / 1.8, abs=2)


def test_drain_time_follows_torricelli_without_friction():
    salt, area = load_salt("msre_fuel"), math.pi / 4 * 0.15**2
    time = drain_time(10.0, 9.0, 1.0, 0.15, 0.001, 0.0, salt, 900.0)
    # even vessel: 2 V (sqrt h1 - sqrt h2) / (h1 - h2) / a / sqrt(2 g)
    assert time == pytest.approx(10.0 / 8 * 2 * (3 - 1) / area / math.sqrt(2 * 9.80665), rel=0.01)


def test_afterheat_falls():
    values = [afterheat(t, 273e6) for t in (1, 600, 3600, 86400, 604800)]
    assert values == sorted(values, reverse=True) and 0.03 < values[0] / 273e6 < 0.08


def test_parts_do_not_run_into_each_other(found):
    s = found["size"]
    assert s["core"] < s["reflector"] < s["inner"] < s["outer"] < s["guard"] < s["pit"] < s["silo"]
    assert s["base"] < s["floor"] < s["tank_bottom"] < s["tank_top"] < s["bottom"] < s["coil_low"] < s["coil_high"] < s["surface"] < s["cover"] < s["ground"]
    half = s["module"] / 2
    assert s["module_circle"] + half < s["inner"] and 2 * s["module_circle"] * math.sin(math.pi / 6) > s["module"]
    # the coolers stand between the way of a lifted module and the wall of the hall
    near = s["pit"] + 0.7 + s["shaft_depth"] + 0.45
    assert s["module_circle"] + half < near and near + s["cooler_width"] < s["hall"]
    assert s["cooler_height"] + s["cooler_length"] / 2 + 0.75 < s["hall_height"] - 0.7 and s["stack"] > s["hall_height"] + s["hall_dome"]
    # as many cooling tubes as the tank says find room in it
    pitch = math.sqrt(2 / math.sqrt(3) * math.pi * s["tank_outer"] ** 2 / s["tank_tubes"])
    assert pitch > 1.5 * s["tank_tube"]


BARE_VESSEL = {"head_depth_share": 0.25, "head_wall": 0.0, "lagging_head": 1.0, "lagging_wall": 1.0}


def test_the_study_of_the_coolers_holds_for_the_present_design():
    text = (Path(__file__).parent.parent / "studies/minor_smr_integral/coolers.toml").read_text(encoding="utf-8")
    cases = {(c["working"], c["side"]): c for c in tomllib.loads(text)["case"]}
    found, now = build(), cases[3, "air"]
    assert found["loss"]["peak"] < found["checks"]["graphite_without_power"][1]
    bare = load_choices()  # the study was made before the vessel got its lagging and the deeper head
    bare["vessel"] |= BARE_VESSEL
    found = work_out(bare)
    # the guard vessel has come closer since, and is a little smaller
    assert found["loss"]["peak"] == pytest.approx(now["graphite_peak"], abs=2)
    # the groove brings 2 % more salt into the tank
    assert now["tank_peak"] == pytest.approx(found["drained"]["peak"], abs=1)
    one_lost = cases[found["size"]["stacks"] - 1, "air"]
    for name in ("graphite", "tank", "gas_cold"):
        peak = "gas_cold" if name == "gas_cold" else f"{name}_peak"
        assert one_lost[peak] < one_lost[f"{name}_limit"]
    assert cases[1, "air"]["gas_cold"] > now["gas_cold_limit"]  # two coolers would not do


def test_layout_a_stays_critical_for_30_years_and_its_salt_is_subcritical_in_the_tank():
    studies = Path(__file__).parent.parent / "studies"
    burnt = tomllib.loads((studies / "minor_smr_burnup/long_life_purge5_vessel3.toml").read_text(encoding="utf-8"))
    purge = tomllib.loads((studies / "minor_smr_burnup/purge.toml").read_text(encoding="utf-8"))["rate"]["5"]
    assert burnt["design"]["salt_outside"] == pytest.approx(build()["outside"], rel=1e-3)
    last = burnt["step"][-1]
    assert last["year"] == 30
    assert purge["more_neutrons"] and purge["keff_at_the_end"] >= purge["keff_aim"] - 0.005  # mean of the finer runs; one burnup run scatters more than that
    assert min(step["keff"] for step in burnt["step"]) > 1
    tank = tomllib.loads((studies / "minor_smr_integral/tank_burnt.toml").read_text(encoding="utf-8"))
    assert tank["burnup"] == "long_life_purge5_vessel3"
    tank = tank["year"]
    assert [row["year"] for row in tank] == [step["year"] for step in burnt["step"]]
    assert max(max(r["keff"] + 3 * r["keff_sigma"], r["keff_cold"] + 3 * r["keff_cold_sigma"]) for r in tank) < 0.95


def test_the_salt_goes_down_through_the_gap_at_the_wall(found):
    internals = tomllib.loads((Path(__file__).parent.parent / "studies/minor_smr_integral/internals.toml").read_text(encoding="utf-8"))
    studied = next(g for g in internals["gap"] if g["expansion"] == "used" and g["cold"] == 0.004)
    size = found["size"]
    assert size["inner"] - size["reflector"] == pytest.approx(studied["hot"], rel=1e-3)
    # the groove at the mouths of the pipes came after that study
    assert found["outside"] - found["volumes"]["groove"] == pytest.approx(studied["outside_with_ring"], rel=1e-3)
    assert found["held"]["together"] > 5 * (found["held"]["lift"])
    assert size["skirt"] + size["skirt_wall"] < size["inner"]
    assert size["module_circle"] + size["module"] / 2 < size["skirt"]
    # between two modules there is room for a web, and under them for a rib
    assert 2 * size["module_circle"] * math.sin(math.pi / 6) - size["module"] > size["web_wall"]
    assert size["end"] + size["plate"] + size["rib_height"] <= size["coil_low"] - 0.35 + 1e-9


def test_the_design_review_led_to_the_design():
    folder = Path(__file__).parent.parent / "studies" / "minor_smr_integral"
    review = tomllib.loads((folder / "review.toml").read_text(encoding="utf-8"))
    found, chosen = build(), review["layout"]["combined"]
    assert not review["layout"]["design"]["R1"] and not review["layout"]["design"]["failed"]
    before = load_choices()  # with the pipes and the gap that the second round replaced
    before["vessel"] |= {"standoff": 0.00635, "downcomer": 0} | BARE_VESSEL
    before["guard"]["gap"] = 0.15
    before["air"]["stacks"] = 3
    before["internals"] |= {"groove_depth": 0.0, "mouth_loss": 0.0}
    three = load_choices()
    three["air"]["stacks"] = 3
    three["vessel"] |= BARE_VESSEL
    assert chosen["salt_outside"] == pytest.approx(work_out(before)["outside"], rel=1e-3)
    assert chosen["gas_cold"] == pytest.approx(work_out(three)["air"]["inlet"], abs=0.5)
    assert all(chosen[target] for target in ("R1", "R2", "R3", "R4", "R7"))
    assert found["checks"]["concrete_wall"][0] < 0.95 * found["checks"]["concrete_wall"][1]
    gaps = tomllib.loads((folder / "gaps.toml").read_text(encoding="utf-8"))
    assert gaps["rods"]["worth_6_rods_one_stuck"] > gaps["rods"]["need"]
    plant = tomllib.loads((folder / "plant.toml").read_text(encoding="utf-8"))
    assert plant["one_pump"]["final_flow_share"] > 0.8 and plant["all_pumps_fast_coast"]["above_liquidus"] > 10


def test_dampers_keep_the_fuel_liquid_in_the_study():
    study = tomllib.loads((Path(__file__).parent.parent / "studies/minor_smr_integral/tank_dampers.toml").read_text(encoding="utf-8"))
    assert all(study["first"]["targets"].values())
    assert study["none"]["crust_days"] < 1 and study["first"]["crust_days"] == math.inf
    assert study["first"]["peak"] == pytest.approx(build()["drained"]["peak"], abs=2) and build()["drained"]["liquidus_time"] is None


def test_the_decided_layout_meets_the_limits_that_led_to_it():
    lines = tomllib.loads((Path(__file__).parent.parent / "studies/minor_smr_integral/decided.toml").read_text(encoding="utf-8"))
    assert all(row["met"] for row in lines.values()) and len(lines) > 25
    for name, (value, limit) in build()["checks"].items():
        assert lines[name]["value"] == pytest.approx(value, rel=1e-3) and value <= limit, name


def test_search_changes_the_layout_and_leaves_the_present_one_as_it_is():
    import sys

    sys.path.insert(0, str(RESULTS))
    import freeze

    now = [load_choices()[part][key] for part, key, *_ in freeze.FREE]
    assert freeze.with_values(now) == load_choices()
    outside, room = freeze.quick(now)
    assert outside == pytest.approx(build()["outside"]) and min(room.values()) > 0
    wider = [1.2 * v if key == "return_pipe" else v for v, (_, key, *_) in zip(now, freeze.FREE, strict=True)]
    more, looser = freeze.quick(wider)
    assert more > outside and looser["return_speed"] > room["return_speed"] and looser["pump_head"] > room["pump_head"]


def test_a_rod_pulled_with_the_drives_of_the_design_stays_under_the_limit_of_the_alloy():
    hole = tomllib.loads((RESULTS / "rods.toml").read_text(encoding="utf-8"))["hole"]
    assert hole["all"]["L5_by_the_rules"] and not hole["all"]["L4"]
    assert max(hole[f"by_the_rules{weak}_year_{y}"]["outlet"] for weak in ("", "_weak") for y in (1, 30)) < 977.6


def test_the_design_book_says_what_the_results_say():
    import sys

    sys.path.insert(0, str(RESULTS))
    import book

    text = book.book()
    assert text.count("\n### ") > 12 and "missed" in text
    if book.PLACE.exists():
        assert book.PLACE.read_text(encoding="utf-8") == text, "run studies/minor_smr_integral/book.py"
