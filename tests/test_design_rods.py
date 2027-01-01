import math

import pytest

from minor.design.rods import GRAVITY, Rod, fall


def test_without_fluid_a_rod_falls_freely():
    rod = Rod(0.05, 0.001, 0.055, 4.585)
    found = fall(rod, 1e-9, 1e-5)
    assert found["time"] == pytest.approx(math.sqrt(2 * 4.585 / GRAVITY), rel=2e-3)


def test_a_wider_hole_is_faster_and_gas_is_faster_than_salt():
    times = [fall(Rod(0.05, 0.001, guide, 4.585), 2285.0, 0.0124)["time"] for guide in (0.055, 0.056, 0.065)]
    assert times == sorted(times, reverse=True)
    assert fall(Rod(0.05, 0.001, 0.055, 4.585), 0.6, 4e-5)["time"] < 0.1 * times[0]


def test_a_rod_lighter_than_the_salt_stays_out():
    assert fall(Rod(0.05, 0.001, 0.056, 4.585, absorber_density=1500.0), 2285.0, 0.0124)["time"] == math.inf


def test_a_drive_that_drags_makes_it_slower():
    rod = Rod(0.05, 0.001, 0.056, 4.0)
    weight_in_salt = (rod.density - 2285.0) * math.pi * rod.radius**2 * 4.0 * GRAVITY
    free, dragged, held = (fall(rod, 2285.0, 0.0124, drag=share * weight_in_salt)["time"] for share in (0.0, 0.3, 1.1))
    assert free < dragged < math.inf and held == math.inf


def test_parts_that_do_not_fit_are_refused():
    with pytest.raises(ValueError, match="do not fit"):
        Rod(0.05, 0.001, 0.051, 4.0)


def test_the_study_belongs_to_the_design():
    import tomllib
    from pathlib import Path

    from minor.data.salt import load_salt
    from minor.design.integral import build, load_operation
    from minor.design.reference import load_design

    study = tomllib.loads((Path(__file__).parent.parent / "studies/minor_smr_integral/rods.toml").read_text(encoding="utf-8"))
    hole, tube = study["hole"]["all"], study["tube"]["all"]
    assert hole["L1"] and hole["L2"] and hole["L3"] and not hole["L4"] and not tube["L2"]
    # a rod pulled at the speed of the old drive passes the limit of the fuel by 0.6 K; the drive of the design does not
    assert not hole["L5"] and hole["L5_by_the_rules"]
    assert min(study["allowed_in_operation"].values()) > load_operation()["single_rod_worth"]
    salt, cold = load_salt("msre_fuel"), load_operation()["inlet_temperature"]
    push = build()["drops"]["core"] * math.pi * 0.051**2
    found = fall(Rod(0.05, 0.001, 0.056, load_design()["core"]["diameter"] / 100), salt.density(cold), salt.viscosity(cold), drag=push)
    assert found["time"] == pytest.approx(hole["fall_s"], rel=0.02)
    assert found["time"] < load_operation()["steam_loss_shutdown_delay"]
