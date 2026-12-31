import copy
import math

import pytest

from minor.design.tritium import (
    ATOMS_PER_CURIE,
    DAY,
    at_temperature,
    distribute,
    load_tritium,
    lost,
    through,
)


@pytest.fixture(scope="module")
def data():
    return load_tritium()


def test_sample_problem_of_oak_ridge(data):
    """ORNL-TM-4804, fig. 5C: every flow within 1 % (J1)."""
    found = distribute(data["msbr"])
    printed = {"steam": 1.76310e17, "all_into_steam": 1.71072e17, "into_coolant": 2.39047e17, "all_into_coolant": 2.38501e17,
               "coolant_walls": 5.79300e16, "coolant_purge": 4.80662e15, "coolant_concentration": 5.34069e10,
               "all_coolant_concentration": 5.74012e10, "fuel_walls": 3.67847e15, "graphite": 4.44419e16,
               "graphite_fluoride": 2.32435e17, "fuel_purge": 5.12791e16, "fuel_purge_fluoride": 9.11861e15,
               "fuel_concentration": 2.84884e11, "all_fuel_concentration": 2.85340e11, "fluoride_concentration": 1.49235e12}
    for name, value in printed.items():
        assert found[name] == pytest.approx(value, rel=0.01), name


def test_compounds_in_the_coolant_as_extrapolated_by_oak_ridge(data):
    """ORNL/TM-5759, table 10, shares in percent (J2)."""
    plant = copy.deepcopy(data["msbr"])
    plant["graphite"]["area"] = 0.0
    names = ("fuel_purge", "fuel_purge_fluoride", "fuel_walls", "coolant_purge", "compounds", "coolant_walls", "steam")
    for ratio, printed in ((0.0, (17.1, 2.1, 1.2, 1.6, 0.0, 19.0, 58.9)), (4000.0, (16.4, 2.1, 1.2, 0.004, 80.1, 0.05, 0.16))):
        found = distribute(plant, ratio, data["compounds"]["removed"])
        for name, value in zip(names, printed, strict=True):
            assert 100 * found[name] / plant["production"] == pytest.approx(value, abs=1.0), (ratio, name)


@pytest.mark.parametrize("ratio", [0.0, 50.0, 4000.0])
def test_nothing_is_lost(data, ratio):
    found = distribute(data["msbr"], ratio, 0.8)
    out = ("fuel_walls", "graphite", "graphite_fluoride", "fuel_purge", "fuel_purge_fluoride", "coolant_walls", "coolant_purge",
           "compounds", "steam")
    assert sum(found[k] for k in out) == pytest.approx(data["msbr"]["production"], rel=1e-9)
    assert found["into_coolant"] == pytest.approx(sum(found[k] for k in out[5:]), rel=1e-6)


def test_a_wall_lets_equal_pressures_rest(data):
    wall = data["msbr"]["exchanger"]
    inside = 1e11
    flow = through(wall, inside, inside * wall["henry"] / wall["henry_out"])[0]
    assert abs(flow) < 1e-6 * wall["film"] * wall["area"] * inside
    assert through(wall, inside, 0.0)[0] > 0 > through(wall, 0.0, inside)[0]


def test_a_loss_through_film_and_metal_fits_both():
    wall = {"area": 2.0, "film": 0.1, "henry": 1e-17, "permeability": 1e15, "thickness": 10.0}
    flow = lost(wall, 1e12)
    at_metal = 1e12 - flow / 0.2
    assert flow == pytest.approx(1e15 * 2 / 10 * math.sqrt(1e-17 * at_metal), rel=1e-9)


def test_coefficients_follow_the_table(data):
    for rows in (v for k, v in data["against_temperature"].items() if k != "source"):
        for temperature, value in rows:
            assert at_temperature(rows, temperature) == pytest.approx(value, rel=0.12)


def test_curies():
    assert 2420 * ATOMS_PER_CURIE / DAY == pytest.approx(5.8e17, rel=0.01)  # both in the reports


def test_the_study_belongs_to_the_design():
    import tomllib
    from pathlib import Path

    from minor.design.integral import build

    study = tomllib.loads((Path(__file__).parent.parent / "studies/minor_smr_integral/tritium.toml").read_text(encoding="utf-8"))
    start = study["start"]["design"]
    assert sum(start.values()) == pytest.approx(study["production"]["year_0"], rel=1e-3)
    assert study["targets"]["J3"] and study["targets"]["J4"] and not study["targets"]["J5"]
    coil, modules = build()["coil"], build()["size"]["modules"]
    assert 1e4 * coil.area * modules == pytest.approx(1.377e7, rel=0.02)  # the tubes of the study
