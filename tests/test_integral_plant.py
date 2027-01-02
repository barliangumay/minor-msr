"""The plant of the single vessel against its design, and what it does without pumps."""

import math
import tomllib
from pathlib import Path

import pytest

from minor.design.integral import build, load_choices, load_operation
from minor.design.integral_plant import block, integral_plant, integral_thermal


@pytest.fixture(scope="module")
def steady():
    return integral_plant(integral_thermal(freezing=True))


def cells(plant, name, network="fuel"):
    part = getattr(plant.modules["thermal"], network)
    return plant.fields[f"{network}_temperature"].values[part.cells[name]]


def test_it_holds_the_salt_of_the_design(steady):
    assert steady.modules["thermal"].fuel.volumes.sum() == pytest.approx(build()["fuel_volume"], rel=1e-9)


def test_steady_state_meets_the_design_point(steady):
    limits, module = load_operation(), build()
    assert steady.fields["power"].values[0] == pytest.approx(limits["thermal_power"], rel=1e-9)
    assert steady.fields["mass_flow_rate"].values[0] == pytest.approx(module["flow"], rel=0.01)
    assert cells(steady, "core")[0] == pytest.approx(limits["inlet_temperature"], abs=5)
    assert cells(steady, "core")[-1] == pytest.approx(limits["outlet_temperature"], abs=5)


def test_a_finer_mesh_changes_little(steady):
    fine = integral_plant(integral_thermal(freezing=True, refine=2))
    for at in (0, -1):
        assert cells(fine, "tubes")[at] == pytest.approx(cells(steady, "tubes")[at], abs=2)


def lowest(plant, steam, seconds):
    low = math.inf
    while plant.time < seconds:
        plant.step(0.5, inserted_reactivity=0.0, pump_drive=0.0, coolant_drive=1.0, sink_fraction=steam(plant.time + 0.5))
        low = min(low, plant.fields["fuel_temperature"].values.min())
    return low


def test_the_steam_has_to_be_cut_back_when_the_pumps_stop():
    limits = load_operation()
    delay, liquidus = limits["steam_cutback_delay"], integral_thermal(freezing=True).fuel.salt.liquidus
    full = integral_plant(integral_thermal(freezing=True))
    assert lowest(full, lambda _: 1.0, 80) == pytest.approx(liquidus, abs=1)
    cut = integral_plant(integral_thermal(freezing=True))
    assert lowest(cut, lambda t: 1 - 0.95 * min(max(t - delay, 0) / 30, 1), 160) > liquidus + 30


def test_salt_runs_back_through_a_pump_at_rest():
    plant = integral_plant(integral_thermal(check_valves=False))
    names = [p.name for p in plant.modules["thermal"].fuel.pipes]
    while plant.time < 40:
        plant.step(0.5, inserted_reactivity=0.0, pump_drive=[0.0, 1.0, 1.0])
    flows = dict(zip(names, plant.fields["pipe_flow_rate"].values, strict=True))
    assert flows["pump_a"] < 0 < flows["pump_b"]
    assert flows["pump_a"] + flows["pump_b"] + flows["pump_c"] == pytest.approx(flows["core"])


def test_check_valves_of_the_design_keep_most_of_the_flow():
    plant = integral_plant(integral_thermal())
    full = plant.fields["mass_flow_rate"].values[0]
    while plant.time < 40:
        plant.step(0.5, inserted_reactivity=0.0, pump_drive=[0.0, 1.0, 1.0])
    assert plant.fields["mass_flow_rate"].values[0] > 0.8 * full


def test_modules_shown_apart_change_nothing_until_one_is_blocked(steady):
    thermal = integral_thermal(freezing=True, apart=1)
    plant = integral_plant(thermal)
    assert thermal.fuel.volumes.sum() == pytest.approx(steady.modules["thermal"].fuel.volumes.sum())
    assert plant.fields["mass_flow_rate"].values[0] == pytest.approx(steady.fields["mass_flow_rate"].values[0], rel=1e-6)
    assert cells(plant, "tubes_b") == pytest.approx(cells(steady, "tubes"), abs=0.01)
    block(thermal.fuel, "tubes_b")
    while plant.time < 20:
        plant.step(0.5, inserted_reactivity=0.0, pump_drive=1.0, coolant_drive=1.0, sink_fraction=1.0)
    flows = dict(zip([p.name for p in thermal.fuel.pipes], plant.fields["pipe_flow_rate"].values, strict=True))
    assert abs(flows["tubes_b"]) < 0.01 * flows["tubes"]
    assert 0.8 * flows["core"] < flows["tubes"]


def test_kinetics_of_another_salt_reach_the_plant():
    plant = integral_plant(integral_thermal(), {"salt_coefficient": -1e-5})
    assert plant.modules["neutronics"].coefficients[0] == -1e-5


def test_the_plant_runs_on_the_salt_of_its_own_burnup(steady):
    studies = Path(__file__).parents[1] / "studies"
    read = lambda path: tomllib.loads((studies / path).read_text(encoding="utf-8"))["case"]  # noqa: E731
    salt = next(c for c in read("minor_smr_burnup/coefficients.toml") if c["core"] == "long_life_purge5_vessel3" and c["year"] == 16.5)
    born = next(c for c in read("minor_smr_plant/kinetics_long_life_purge5_vessel3.toml") if c["year"] == 16.5)
    neutronics = steady.modules["neutronics"]
    assert neutronics.coefficients[0] == pytest.approx(salt["salt_coefficient"][0])
    assert sum(neutronics.coefficients) == pytest.approx(salt["total_coefficient"][0])
    assert load_choices()["kinetics"]["generation_time"] == born["generation_time"]
    assert list(load_choices()["kinetics"]["delayed_fractions"]) == born["beta_born"]
