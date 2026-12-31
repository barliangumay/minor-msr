import pytest

from minor.design import offgas


def test_adsorption_at_the_temperature_of_the_report():
    # "0.5 ft3/lb" at 340 F
    assert offgas.adsorption(444.3) / offgas.FOOT3_PER_POUND == pytest.approx(0.5, rel=0.01)


def test_bed_of_the_report():
    # 48 h, 11 scfm (60 F, 1 atm); the 63 360 lb of the report leave out the change of volume with heat and pressure
    flow = 11 * 0.0283168 / 60
    mass = 48 * 3600 * flow / offgas.adsorption(444.3)
    assert mass / 0.453592 == pytest.approx(63360, rel=0.01)
    assert offgas.bed_mass(48 * 3600, flow, 444.3, 101325) == pytest.approx(mass * 444.3 / 273.15)


def test_middle_of_a_heated_rod():
    # q r^2 / 4k
    assert offgas.centre_rise(100.0, 1.0, 0.05) == pytest.approx(100 * offgas.CHARCOAL_DENSITY * 0.025**2 / 4 / offgas.CHARCOAL_CONDUCTIVITY)


def test_bubbles_that_hold_much_gas_leave_only_the_surface_to_slow_them():
    surface = 2.5e-4 / 6 / 2e-4 / 0.005
    assert offgas.bubble_time(0.005, 2.5e-4, 2e-4, 1e-9, 1.0) == pytest.approx(surface, rel=0.03)
    # bubbles that are in balance with the salt: the salt holds solubility / void of what they hold
    assert offgas.bubble_time(0.005, 2.5e-4, 10.0, 2e-4, 400.0) == pytest.approx(400 * (1 + 2e-4 / 0.005), rel=1e-3)


def test_radiation():
    assert offgas.radiating(0.0, 1.0, 0.8, 700.0) == pytest.approx(700.0)
    assert offgas.radiating(5.670e-8 * 0.8 * (900**4 - 700**4), 1.0, 0.8, 700.0) == pytest.approx(900.0)


def test_bundle_without_heat_goes_to_its_surroundings_and_energy_is_kept():
    cold = offgas.radiating_bundle(lambda t: 0.0, 0.18, 0.39, 3.6, 0.0133, 1e5, 900.0, 900.0, 3600.0)
    assert cold["peak"] == pytest.approx(900.0)
    # nothing leaves for a short time: all heat stays in the steel
    warm = offgas.radiating_bundle(lambda t: 1e5, 0.18, 0.39, 3.6, 0.0133, 8e5, 900.0, 900.0, 100.0)
    assert warm["peak"] == pytest.approx(900 + 1e5 * 100 / 8e5, abs=1.0)


def test_steady_bundle_gives_off_what_it_makes():
    found = offgas.radiating_bundle(lambda t: 2e4, 0.18, 0.39, 3.6, 0.0133, 2e5, 800.0, 800.0, 20000.0)
    assert found["outer_peak"] == pytest.approx(offgas.radiating(2e4, 2 * 3.14159 * 0.39 * 3.6, 0.4, 800.0), abs=1.0)
    assert found["peak"] > found["outer_peak"]
