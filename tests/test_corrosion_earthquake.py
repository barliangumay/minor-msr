import math

import pytest

from minor.design import corrosion, earthquake


def test_msre_lost_no_more_chromium_than_diffusion_allows():
    # ORNL-4541: like all chromium out of 0.2 mil after 22 000 h at 1200 F, with a gradient 2 mils deep
    found = corrosion.stripped(922, 22000 * 3600)
    assert 0.2 * 25.4e-6 < found["equivalent"] < 3 * 0.2 * 25.4e-6
    # the gradient reached further than diffusion through the grains explains: along their borders it is faster
    assert 2 < 2 * 25.4e-6 / found["gradient"] < 3


def test_diffusion_fits_the_figure_of_the_report():
    assert math.log10(corrosion.chromium_diffusion(1000) * 1e4) == pytest.approx(-13.28, abs=0.05)


def test_products_with_the_charge_of_uranium_free_nothing():
    assert corrosion.freed({"Zr": 0.5, "Sr": 1.0}) == 0
    assert corrosion.freed({"Mo": 1.0, "Xe": 1.0}) == 4


def test_spectrum_at_its_corners():
    assert earthquake.spectrum(2.5) == pytest.approx(0.3 * 9.81 * 3.13)
    assert earthquake.spectrum(50) == pytest.approx(0.3 * 9.81)


def test_slender_tube_bends_like_a_cantilever():
    r, t, length, mass, e = 0.05, 0.002, 10.0, 25.0, 2e11
    exact = 3.516 / 2 / math.pi * math.sqrt(e * math.pi * r**3 * t / (mass / length) / length**4)
    assert earthquake.hanging_tube(r, t, length, mass, e)["frequency"] == pytest.approx(exact, rel=0.02)


def test_wide_shallow_tank_has_a_slow_wave():
    assert earthquake.wave(10, 1) < earthquake.wave(2, 2) < 1.0
