import pytest

from minor.adapters.openmc_msre import load_spec, salt_weight_percent

SPEC = load_spec()


def test_salt_composition_reproduces_reported_uranium_content():
    # benchmark report: 1.409 wt% U-235, 3.065 wt% U-238 in the fuel salt at criticality
    percent = salt_weight_percent(SPEC)
    assert percent["U235"] == pytest.approx(1.409, abs=0.02)
    assert percent["U238"] == pytest.approx(3.065, abs=0.05)
    assert sum(percent.values()) == pytest.approx(100)


def test_geometry_places_materials_where_the_report_does():
    pytest.importorskip("openmc")
    from minor.adapters.openmc_msre import build_model

    geometry = build_model(SPEC).geometry
    pitch = SPEC["stringer_width"]

    def at(x, y, z):
        return geometry.find((x, y, z))[-1].fill.name

    assert at(0, 0, 80) == "graphite"  # centre of a stringer
    assert at(pitch / 2, 0, 80) == "salt"  # fuel channel on the stringer face
    assert at(pitch / 2, pitch / 2, 80) == "graphite"  # stringer corner
    assert at(72.5, 0, 80) == "salt"  # downcomer
    assert at(71.4, 0, 80) == "inor8"  # core can
    assert at(75.0, 0, 80) == "inor8"  # vessel wall
    assert at(0, 0, 180) == "salt"  # upper head
    assert at(0, 0, -20) == "lower_head"


def test_fuel_channel_area():
    pytest.importorskip("openmc")
    import numpy as np

    from minor.adapters.openmc_msre import build_model

    geometry = build_model(SPEC).geometry
    half = SPEC["stringer_width"] / 2
    points = (np.arange(200) + 0.5) / 200 * 2 * half - half
    salt = sum(geometry.find((x, y, 80))[-1].fill.name == "salt" for x in points for y in points)
    width, length = SPEC["channel_width"], SPEC["channel_length"]
    # one cell holds four half channels, so two full rounded-rectangle channels
    channel = width * length - (4 - np.pi) * (width / 2) ** 2
    assert salt / 200**2 == pytest.approx(2 * channel / (2 * half) ** 2, rel=0.01)


def test_control_rod_thimbles_sit_around_the_axis():
    pytest.importorskip("openmc")
    from minor.adapters.openmc_msre import build_model

    geometry = build_model(SPEC).geometry
    pitch = SPEC["stringer_width"]

    def at(x, y):
        return geometry.find((x, y, 80))[-1].fill

    for x, y in ((-pitch, pitch), (pitch, pitch), (-pitch, -pitch)):
        assert at(x, y) is None  # inside a thimble: void
        assert at(x + 2.46, y).name == "inor8"  # thimble wall
        assert at(x + 2.9, y).name == "salt"  # salt between thimble and graphite
    assert at(pitch, -pitch).name == "graphite"  # sample basket position: plain stringer
    assert at(0, 0).name == "graphite"


def test_rod_poison_mass_matches_the_design_table():
    import math

    rod = SPEC["rod"]
    area = math.pi * (rod["poison_outer_radius"] ** 2 - rod["poison_inner_radius"] ** 2)
    kilograms = area * rod["section_length"] * rod["smeared_density"] * 0.70 / 1000
    assert kilograms == pytest.approx(1.2, abs=0.05)  # Gd2O3 per rod, ORNL-TM-728 table 5.4


def test_rods_reach_into_the_top_of_the_core():
    pytest.importorskip("openmc")
    from minor.adapters.openmc_msre import build_model

    geometry = build_model(SPEC).geometry
    pitch = SPEC["stringer_width"]
    radius = (SPEC["rod"]["poison_outer_radius"] + SPEC["rod"]["poison_inner_radius"]) / 2

    def at(x, y, z):
        fill = geometry.find((x + radius, y, z))[-1].fill
        return None if fill is None else fill.name

    regulating, *shims = (pitch, pitch), (-pitch, pitch), (-pitch, -pitch)
    assert at(*regulating, 147.0) is None and at(*regulating, 150.0) == "poison"
    for shim in shims:
        assert at(*shim, 158.0) is None and at(*shim, 161.0) == "poison"
        assert at(*shim, 180.0) == "poison"  # continues through the upper head


def test_salt_weight_percent_matches_the_benchmark_table():
    # benchmark report table 4.6, nominal salt
    percent = salt_weight_percent(SPEC)
    uranium = sum(v for k, v in percent.items() if k.startswith("U"))
    measured = (percent["Li"], percent["Be"], percent["Zr"], uranium)
    assert measured == pytest.approx((10.957, 6.349, 11.101, 4.495), rel=0.001)


def test_the_detailed_model_adds_basket_shield_and_minor_elements():
    pytest.importorskip("openmc")
    from minor.adapters.openmc_msre import build_model

    model = build_model(SPEC, detailed=True)
    pitch = SPEC["stringer_width"]

    def at(x, y, z):
        fill = model.geometry.find((x, y, z))[-1].fill
        return None if fill is None else fill.name

    assert at(pitch, -pitch, 80) == "basket"
    assert at(pitch + 2.9, -pitch, 80) == "salt"
    assert at(90, 0, 80) is None  # between vessel and insulation
    assert at(110, 0, 80) == "vermiculite"
    assert at(140, 0, 80) == "thermal_shield"
    assert at(0, 0, 250) == "thermal_shield"
    inor = next(m for m in model.materials if m.name == "inor8")
    assert "B10" in inor.get_nuclides() and "Co59" in inor.get_nuclides()
    plain = next(m for m in build_model(SPEC).materials if m.name == "inor8")
    assert "B10" not in plain.get_nuclides()
