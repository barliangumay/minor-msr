"""Gap, downcomer and hold-down of the graphite in the single vessel."""

import math
import tomllib
from pathlib import Path

import pytest

from minor.data.salt import load_salt
from minor.design.internals import (
    Annulus,
    boron_use,
    delayed_flux,
    graphite_growth,
    hold_down,
    metal_growth,
    plate_thickness,
    rib_stress,
    shell_load,
    web_stress,
    widening,
)


def test_metal_grows_more_than_graphite_and_nothing_grows_at_room_temperature():
    assert metal_growth(294.0) == graphite_growth(294.0) == 0
    assert metal_growth(839.0) > 2 * graphite_growth(839.0)
    # 5.7e-6 per degree F at 80 F, over a small step
    assert metal_growth(295.0) == pytest.approx(5.7e-6 * 1.8, rel=0.01)
    assert metal_growth(839.0, mean=True) > metal_growth(839.0)
    assert widening(2.8, 839.0, table_3_4=True) < widening(2.8, 839.0) < widening(2.8, 839.0, mean=True)


def test_a_thin_ring_is_a_slot():
    ring, salt = Annulus(2.8, 0.01, 6.0), load_salt("msre_fuel")
    assert ring.area == pytest.approx(2 * math.pi * 2.805 * 0.01)
    assert ring.volume == pytest.approx(6 * ring.area)
    assert ring.drop(salt, 1000.0, 839.0, 1.5) > ring.drop(salt, 1000.0, 839.0, 0.0) > ring.drop(salt, 500.0, 839.0, 0.0)


def test_forces_on_the_graphite():
    alone = hold_down(1000.0, 2000.0, 2200.0, 0.0, 1.0, 0.0)
    assert alone["together"] == pytest.approx(1000.0 * 0.1 * 9.80665)
    assert hold_down(1000.0, 2200.0, 2200.0, 2.0, 3.0, 0.0)["together"] == pytest.approx(2200 * 9.80665 * 6)


def test_plate_and_skirt():
    thick = plate_thickness(1e5, 1.0, 30e6)
    assert 0.75 * 1e5 / thick**2 == pytest.approx(30e6)
    short, tall = shell_load(1e6, 1.0, 0.01, 1.0, 2e11), shell_load(1e6, 1.0, 0.01, 200.0, 2e11)
    assert short["stress"] == pytest.approx(1e6 / (2 * math.pi * 0.01))
    assert tall["buckling"] < short["buckling"]


def test_the_downcomer_holds_less_salt_than_the_pipes_in_every_case():
    text = (Path(__file__).parent.parent / "studies/minor_smr_integral/internals.toml").read_text(encoding="utf-8")
    found = tomllib.loads(text)
    assert all(case["outside_with_ring"] < case["outside_with_pipes"] for case in found["gap"])
    assert found["hold_down"]["H5"]


def test_boron_is_used_as_neutrons_arrive_and_the_layer_only_sets_the_share():
    thin, thick = boron_use(1e12, 1e9, 0.003, 0.7, 840.0), boron_use(1e12, 1e9, 0.006, 0.7, 840.0)
    assert thin["captures_per_cm2"] == thick["captures_per_cm2"] == pytest.approx((2.5e20, 5e20))
    assert thin["share_used"][0] == pytest.approx(2 * thick["share_used"][0])
    assert thin["pressure"][1] == pytest.approx(2 * thick["pressure"][1])


def test_delayed_neutrons_follow_the_share_of_salt_in_the_ring():
    # 3.2e-11 W is one fission a second; half of 2.43 neutrons through 1 cm2 at a mean cosine of a half
    assert delayed_flux(3.2e-11, 1.0, 1.0, 1e-4) == pytest.approx(2.43)
    assert delayed_flux(273e6, 0.0054, 0.1, 100.0) == pytest.approx(2 * delayed_flux(273e6, 0.0054, 0.05, 100.0))


def test_three_millimetres_of_boron_carbide_protect_the_vessel():
    """Target H6 of docs/design/design-review.md."""
    folder = Path(__file__).parent.parent / "studies/minor_smr_integral"
    layers = tomllib.loads((folder / "boron_layer.toml").read_text(encoding="utf-8"))["case"]
    bare, thin = layers[0], layers[1]
    assert thin["vessel_thermal_flux"] <= 0.1 * bare["vessel_thermal_flux"]
    assert abs(thin["keff"] - bare["keff"]) <= 300e-5
    life = tomllib.loads((folder / "layer_life.toml").read_text(encoding="utf-8"))
    assert life["layer"][0]["share_used"][1] < 0.5
    assert life["wall"]["fast_fluence"] < 0.1 * life["wall"]["fast_fluence_without_layer"]


def test_webs_and_ribs_as_beams():
    # one beam over the diameter, load growing from the axis: M = F R / 6
    assert web_stress(6.0, 1.0, 2, 1.0, 1.0) == pytest.approx(6.0)
    # q L^2 / 12 over b h^2 / 6
    assert rib_stress(100.0, 1.0, 2.0, 0.1, 0.2) == pytest.approx(100 * 4 / 12 / (0.2 * 0.01 / 6))
