"""The sizing method against two exchangers that ORNL designed. Targets: plan of 28 December 2026."""

import pytest

from minor.design.exchanger import load_exchanger, required_area


def ratio(name: str, value: str) -> float:
    exchanger, tube_side, shell_side, reported = load_exchanger(name)
    out = required_area(exchanger, tube_side, shell_side, reported["fouling"])
    return out[value] / reported[value]


def test_msdr_area():
    assert ratio("msdr", "area") == pytest.approx(1, abs=0.15)


def test_msdr_tube_drop():
    assert ratio("msdr", "tube_drop") == pytest.approx(1, abs=0.20)


def test_msre_area_with_the_properties_of_its_designers():
    assert ratio("msre", "area") == pytest.approx(1, abs=0.15)


@pytest.mark.parametrize("name", ["msdr", "msbr"])
def test_geometry_gives_the_reported_area_and_salt(name):
    exchanger, _, _, reported = load_exchanger(name)
    assert exchanger.area == pytest.approx(reported["area"], rel=0.01)
    assert exchanger.tube_volume == pytest.approx(reported["tube_volume"], rel=0.01)


@pytest.mark.parametrize("name", ["msdr", "msre", "msbr"])
def test_heat_and_temperatures_give_nearly_the_reported_flow(name):
    _, *streams, reported = load_exchanger(name)
    for stream, side in zip(streams, ("tube_side", "shell_side"), strict=True):
        assert stream.mass_flow == pytest.approx(reported[f"{side}_flow"], rel=0.15)


@pytest.mark.parametrize("name", ["msdr", "msbr"])
def test_shell_drop_of_the_disk_and_doughnut_exchangers(name):
    assert ratio(name, "shell_drop") == pytest.approx(1, abs=0.20)
