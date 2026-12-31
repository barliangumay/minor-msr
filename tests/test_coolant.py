"""Coolant salt candidates of design phase D0. Values: ORNL-TM-2316 and ORNL/TM-5325."""

import numpy as np
import pytest

from minor.data.salt import load_salt
from minor.design.coolant import compare

FLIBE, FLUOROBORATE = "lif_bef2_coolant", "nabf4_naf_coolant"


def test_flibe_values_at_600_c_are_those_of_the_report():
    salt = load_salt(FLIBE)
    assert salt.liquidus == pytest.approx(458 + 273.15)
    assert salt.density(873.15) == pytest.approx((2.214 - 4.2e-4 * 600) * 1000)
    assert salt.viscosity(873.15) == pytest.approx(0.116e-3 * np.exp(3755 / 873.15))
    assert salt.heat_capacity(873.15) == pytest.approx(0.57 * 4184, rel=1e-3)
    assert salt.conductivity(873.15) == pytest.approx(1.0)


def test_fluoroborate_values_at_600_c_are_those_of_the_report():
    salt = load_salt(FLUOROBORATE)
    assert salt.liquidus == pytest.approx(385 + 273.15)
    assert salt.density(873.15) == pytest.approx((2.27 - 7.4e-4 * 600) * 1000)
    # measured, ORNL/TM-5325 table 1.1: 1.91 cP at 454 C, 1.07 cP at 621 C, 0.4 W/(m K)
    assert salt.viscosity(727.15) == pytest.approx(1.91e-3, rel=1e-3)
    assert salt.viscosity(894.15) == pytest.approx(1.07e-3, rel=1e-3)
    assert salt.heat_capacity(873.15) == pytest.approx(0.360 * 4184, rel=1e-3)
    assert salt.conductivity(873.15) == pytest.approx(0.4)
    # BF3 above the melt: log10 P[torr] = 9.024 - 5920/T
    torr = 10 ** (9.024 - 5920 / 873.15)
    assert salt.vapor_pressure(873.15) == pytest.approx(torr * 133.322, rel=1e-3)


def test_a_salt_without_vapor_pressure_data_says_so():
    with pytest.raises(ValueError, match="vapor_pressure"):
        load_salt("msre_fuel").vapor_pressure(873.15)


def test_compare_gives_flow_and_temperature_difference_of_the_exchanger():
    result = compare(FLUOROBORATE, 273e6, 728.0, 894.0, fuel_inlet=838.7, fuel_outlet=949.8)
    mass = 273e6 / (load_salt(FLUOROBORATE).heat_capacity(811.0) * 166.0)
    assert result["mass_flow"] == pytest.approx(mass)
    assert result["volume_flow"] == pytest.approx(mass / load_salt(FLUOROBORATE).density(811.0))
    hot_end, cold_end = 949.8 - 894.0, 838.7 - 728.0
    assert result["lmtd"] == pytest.approx((cold_end - hot_end) / np.log(cold_end / hot_end))
    assert result["freeze_margin"] == pytest.approx(728.0 - 658.15)


def test_compare_shows_that_flibe_freezes_at_the_cold_leg_of_the_reference_design():
    assert compare(FLIBE, 273e6, 728.0, 894.0, 838.7, 949.8)["freeze_margin"] < 0


def test_compare_refuses_a_coolant_hotter_than_the_fuel():
    with pytest.raises(ValueError, match="fuel"):
        compare(FLIBE, 273e6, 780.0, 960.0, 838.7, 949.8)


def test_compare_gives_heat_transfer_and_pumping_in_the_same_tubes():
    """Dittus-Boelter at one velocity, and turbulent friction at one geometry."""
    salt = load_salt(FLIBE)
    result = compare(FLIBE, 273e6, 780.0, 894.0, 838.7, 949.8)
    rho, cp = salt.density(837.0), salt.heat_capacity(837.0)
    mu, k = salt.viscosity(837.0), salt.conductivity(837.0)
    assert result["heat_transfer_index"] == pytest.approx(rho**0.8 * cp**0.4 * k**0.6 / mu**0.4)
    assert result["pumping_index"] == pytest.approx(
        mu**0.25 * rho**0.75 * result["volume_flow"] ** 2.75
    )
