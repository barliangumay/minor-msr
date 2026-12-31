from dataclasses import replace

import pytest

from minor.design.exchanger import Exchanger, Stream, required_area, size


class Constant:
    """A salt whose properties do not change with temperature."""

    def __init__(self, density, viscosity, heat_capacity, conductivity):
        self.values = density, viscosity, heat_capacity, conductivity

    def density(self, T):
        return self.values[0]

    def viscosity(self, T):
        return self.values[1]

    def heat_capacity(self, T):
        return self.values[2]

    def conductivity(self, T):
        return self.values[3]


FUEL, COOLANT = Constant(2200.0, 0.008, 2000.0, 1.0), Constant(1900.0, 0.0014, 1500.0, 0.4)
HX = Exchanger(tubes=1400, outer=0.009525, wall=0.000889, pitch=0.015, length=9.0, shell=0.70,
               baffle_spacing=0.2, wall_conductivity=20.0, layout="segmental")
HEAT = 1e8
HOT = Stream(FUEL, HEAT / (2000.0 * 110), 950.0, 840.0)
COLD = Stream(COOLANT, HEAT / (1500.0 * 160), 730.0, 890.0)


def tenth(stream):
    return replace(stream, mass_flow=stream.mass_flow / 10)


def test_constant_properties_give_the_lmtd_area():
    out = required_area(HX, HOT, COLD)
    assert out["heat"] == pytest.approx(HEAT)
    assert out["area"] == pytest.approx(HEAT / (out["overall"] * out["lmtd"]), rel=1e-3)


def test_the_resistances_add_up():
    out = required_area(HX, HOT, COLD, fouling=1e-5)
    inside = HX.outer / (HX.outer - 2 * HX.wall) / out["tube_coefficient"]
    clean = required_area(HX, HOT, COLD)
    assert 1 / out["overall"] == pytest.approx(1 / clean["overall"] + 1e-5)
    assert 1 / clean["overall"] > inside + 1 / out["shell_coefficient"]


def test_fuel_in_the_shell_works_too():
    out = required_area(HX, COLD, HOT)
    assert out["area"] > 0
    assert out["lmtd"] == pytest.approx(required_area(HX, HOT, COLD)["lmtd"])


def test_streams_must_carry_the_same_heat():
    with pytest.raises(ValueError, match="heat"):
        required_area(HX, HOT, replace(COLD, mass_flow=2 * COLD.mass_flow))


def test_crossing_temperatures_are_refused():
    hotter = Stream(COOLANT, HEAT / (1500.0 * 230), 730.0, 960.0)
    with pytest.raises(ValueError, match="cross"):
        required_area(HX, HOT, hotter)


def test_pitch_not_above_tube_is_refused():
    with pytest.raises(ValueError, match="pitch"):
        replace(HX, pitch=HX.outer)


def test_wall_thicker_than_the_tube_is_refused():
    with pytest.raises(ValueError, match="wall"):
        replace(HX, wall=HX.outer / 2)


def test_tubes_that_do_not_fit_are_refused():
    with pytest.raises(ValueError, match="shell"):
        replace(HX, tubes=100 * HX.tubes)


def test_size_closes():
    sized = size(HX, HOT, COLD)
    assert sized.area == pytest.approx(required_area(sized, HOT, COLD)["area"], rel=1e-6)


def test_laminar_part_load_uses_the_laminar_coefficient():
    out = required_area(HX, tenth(HOT), tenth(COLD))
    bore = HX.outer - 2 * HX.wall
    assert out["tube_coefficient"] == pytest.approx(4.36 * 1.0 / bore)  # k = 1 W/(m K)
    assert size(HX, tenth(HOT), tenth(COLD)).area == pytest.approx(out["area"])
    assert out["area"] > required_area(HX, HOT, COLD)["area"] / 10


def test_turning_at_the_baffles_costs_pressure():
    """Two crossings of the shell instead of one: twice the rows and twice the turns."""
    one, two = (required_area(replace(HX, length=n * HX.baffle_spacing), HOT, COLD)["shell_drop"]
                for n in (1, 2))
    assert two == pytest.approx(2 * one)
    narrow = replace(HX, cut=0.15)  # smaller openings, more rows across
    assert required_area(narrow, HOT, COLD)["shell_drop"] > required_area(HX, HOT, COLD)["shell_drop"]


def test_window_of_a_disk_and_doughnut_by_hand():
    rings = replace(HX, layout="disk_doughnut", disk=0.5, doughnut=0.45)
    free = 1 - 3.14159265 / 4 * 0.009525**2 / (0.8660254 * 0.015**2)
    ring, hole = free * 0.78539816 * (0.70**2 - 0.5**2), free * 0.78539816 * 0.45**2
    assert [w[0] for w in rings.windows] == pytest.approx([ring, hole])
    assert [w[1] for w in rings.windows] == pytest.approx(
        [0.8 * 0.1 / (0.8660254 * 0.015), 0.8 * 0.225 / (0.8660254 * 0.015)])


@pytest.mark.parametrize("cut", [0.0, 0.5, -0.1])
def test_a_cut_that_leaves_no_window_or_no_rows_is_refused(cut):
    with pytest.raises(ValueError, match="cut"):
        replace(HX, cut=cut)


def test_longer_tubes_lose_more_pressure():
    short, long = (required_area(replace(HX, length=n), HOT, COLD) for n in (5.0, 10.0))
    assert short["tube_drop"] < long["tube_drop"] < 2 * short["tube_drop"]
    assert short["shell_drop"] < long["shell_drop"]


@pytest.mark.parametrize("part", ["disk", "doughnut"])
def test_baffles_wider_than_the_shell_are_refused(part):
    rings = {"disk": 0.5, "doughnut": 0.5} | {part: 2.0}
    with pytest.raises(ValueError, match=part):
        replace(HX, layout="disk_doughnut", **rings)
