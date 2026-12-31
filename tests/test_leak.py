import math

import pytest

from minor.design import leak


def test_solubility_follows_the_measured_values():
    for temperature, value in leak.HENRY.items():
        assert leak.henry(temperature) * leak.ATMOSPHERE / 1000 == pytest.approx(value, rel=0.06)


def test_boron_in_a_kilogram_of_coolant():
    # 0.92 mol of NaBF4 in 0.92 x 109.8 + 0.08 x 42.0 = 104.4 g
    assert leak.borate(1.0) * leak.BORON == pytest.approx(0.0953, rel=1e-3)


def test_pressure_is_moles_over_volume_and_solubility():
    moles = 0.0846 * 1000 * 2.0  # what 2 m^3 hold at 1 atm and 873 K
    assert leak.bf3_pressure(moles, 2.0, 873.15) == pytest.approx(leak.ATMOSPHERE, rel=0.06)


def test_pressures_with_the_pumps_at_rest_are_columns_of_salt():
    top, foot = leak.fuel_pressures(5e4, 8.0, 7.0, 3.0, 2000.0, 0.0, 0.0)
    assert top == pytest.approx(5e4 + 2000 * 9.80665)
    assert foot - top == pytest.approx(4 * 2000 * 9.80665)
    assert leak.coolant_pressures(1e5, 7.0, 3.0, 1000.0, 5e3) == pytest.approx((1e5, 1e5 + 4 * 9806.65 + 5e3))


def test_short_tube_gives_the_flow_of_an_orifice_and_a_long_one_less():
    short = leak.through_tube(1e6, 0.008, 0.0, 1900.0, 1.5e-3)
    assert short == pytest.approx(math.pi / 4 * 0.008**2 * math.sqrt(2 * 1900 * 1e6 / 1.5), rel=1e-6)
    assert 0 < leak.through_tube(1e6, 0.008, 10.0, 1900.0, 1.5e-3) < 0.3 * short
    assert leak.through_tube(-1.0, 0.008, 1.0, 1900.0, 1.5e-3) == 0.0


def test_purge_takes_the_boron_out_at_the_rate_of_the_gas():
    # moles leaving per second over moles held: flow x p/(RT) / (V H p)
    held = 20.0 * leak.henry(900.0) * 1000.0
    leaving = 0.01 * 1000.0 / (leak.GAS * 900.0)
    assert leak.purge_time(20.0, 900.0, 0.01) == pytest.approx(held / leaving)
