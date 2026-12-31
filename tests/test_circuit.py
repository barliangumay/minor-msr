from dataclasses import replace

import pytest

from minor.data.salt import load_salt
from minor.design.circuit import GRAVITY, Circuit, Pipe, balance, pipe_drop
from minor.design.exchanger import Exchanger
from minor.design.smr import load_limits

FUEL = load_salt("msre_fuel")
CORE = {"salt_fraction": 0.1877, "diameter": 458.5, "pitch": 2.123, "enrichment": 0.05767}
EXCHANGER = Exchanger(tubes=3000, outer=0.009525, wall=0.000889, pitch=0.0143, length=8.0,
                      shell=1.0, baffle_spacing=0.3, wall_conductivity=20.2,
                      layout="disk_doughnut", disk=0.72, doughnut=0.71)
CIRCUIT = Circuit(loops=1, exchanger=EXCHANGER, pipe=Pipe(0.35, 15.0, 4), coolant="nabf4_naf_coolant",
                  coolant_cold=728.0, coolant_hot=880.0)
TWO = replace(CIRCUIT, loops=2)


def test_msre_pipes_lose_what_the_loop_file_says():
    """8.99 m of 0.1282 m pipe at 1200 gpm: 1.83 m of salt by friction alone (loops/msre.toml)."""
    flow = 1200 * 3.785411784e-3 / 60 * FUEL.density(908.0)
    drop = pipe_drop(Pipe(0.1282, 8.99, 0), FUEL, flow, 908.0)
    assert drop / FUEL.density(908.0) / GRAVITY == pytest.approx(1.83, rel=0.05)


def test_bends_add_to_the_drop():
    straight, bent = (pipe_drop(Pipe(0.35, 15.0, n), FUEL, 1000.0, 900.0) for n in (0, 4))
    assert bent > straight


def test_heat_of_fuel_and_coolant_is_the_power():
    out = balance(CIRCUIT, CORE)
    assert abs(out["energy_error"]) < 1e-6
    assert out["flows"]["core"] == pytest.approx(
        load_limits()["thermal_power"] / FUEL.heat_capacity(894.0) / (949.8 - 838.7), rel=1e-3)


def test_salt_volumes_add_up():
    volumes = balance(TWO, CORE)["salt_volume"]
    assert volumes["total"] == pytest.approx(sum(v for k, v in volumes.items() if k != "total"))
    assert volumes["tubes"] == pytest.approx(2 * EXCHANGER.tube_volume)


def test_the_pump_head_is_the_sum_of_the_drops():
    out = balance(CIRCUIT, CORE)
    assert out["pump_head"] == pytest.approx(
        sum(out["drops"].values()) / FUEL.density(949.8) / GRAVITY)
    assert set(out["drops"]) == {"core", "vessel", "pipes", "exchanger"}


def test_two_loops_carry_half_the_flow_each():
    one, two = balance(CIRCUIT, CORE), balance(TWO, CORE)
    assert two["flows"]["loop"] == pytest.approx(one["flows"]["core"] / 2)
    assert two["drops"]["exchanger"] < one["drops"]["exchanger"]


def test_no_loop_is_refused():
    with pytest.raises(ValueError, match="loops"):
        replace(CIRCUIT, loops=0)
