"""Temperatures across a fuel channel with heat made in the salt itself, and in the graphite."""

import numpy as np
import pytest
from scipy.integrate import solve_bvp

from minor.design.channel import (
    CHANNEL_HEIGHTS,
    axial_shape,
    graphite_rise,
    wall_over_mean,
    wall_rise,
)


def test_laminar_flow_has_the_exact_solutions():
    # parabolic profile: Nu = 48 / 11, and wall - mean = q R^2 / 16 k for heat made in the salt
    from_wall, from_salt = wall_over_mean(1000.0, 15.0)
    assert from_wall == pytest.approx(11 / 48, rel=2e-3)
    assert from_salt == pytest.approx(1 / 64, rel=5e-3)


@pytest.mark.parametrize("reynolds", [1e4, 3e4, 1e5])
def test_turbulent_flow_is_near_gnielinski(reynolds):
    prandtl = 15.0
    friction = (0.79 * np.log(reynolds) - 1.64) ** -2 / 8
    nusselt = friction * (reynolds - 1000) * prandtl / (
        1 + 12.7 * friction**0.5 * (prandtl ** (2 / 3) - 1)
    )
    from_wall, from_salt = wall_over_mean(reynolds, prandtl)
    # a two-layer eddy model against a correlation that is itself good to about 10 %
    assert 1 / from_wall == pytest.approx(nusselt, rel=0.20)
    assert 0 < from_salt < 1 / 64 / 5  # mixing takes most of the self-heating away


def test_more_flow_never_makes_the_wall_hotter():
    values = np.array([wall_over_mean(re, 15.0) for re in np.linspace(1500, 8000, 27)])
    assert (np.diff(values, axis=0) <= 1e-12).all()


def test_graphite_rise_of_an_annulus():
    # insulated outside, cooled inside; by quadrature of k T' = q (b^2 - r^2) / (2 r)
    a, b, q, k = 0.01, 0.03, 1e6, 29.4
    r = np.linspace(a, b, 20001)
    slope = q * (b**2 - r**2) / (2 * r * k)
    assert graphite_rise(a, b, q, k) == pytest.approx(np.trapezoid(slope, r), rel=1e-6)


def test_entrance_of_a_heated_tube():
    # flat heating of the wall, laminar: Shah's fit to the exact local Nusselt number (1 %)
    for graetz in (3.0, 30.0, 300.0):
        from_wall, _ = wall_rise(1000.0, graetz, 1.0, 15.0)
        for i in (20, 40, 60):
            x = CHANNEL_HEIGHTS[i] / graetz
            nusselt = 4.364 + 8.68 * (1000 * x) ** -0.506 * np.exp(-41 * x)
            assert 1 / from_wall[i] == pytest.approx(nusselt, rel=0.04), (graetz, i)


@pytest.mark.parametrize("reynolds", [1000.0, 6000.0, 3e4])
def test_long_channel_is_developed(reynolds):
    from_wall, from_salt = wall_rise(reynolds, 0.5, 1.0, 15.0)
    a, b = wall_over_mean(reynolds, 15.0)
    assert from_wall[-1] == pytest.approx(a, rel=0.03)
    assert from_salt[-1] == pytest.approx(b, rel=0.03)


def test_entrance_of_a_salt_that_heats_itself():
    # Near the wall u = 8 U y / D. With y = eta (k x D / (8 U rho c))^(1/3) the excess over the inlet is
    # q (y / eta)^2 / k g(eta), g'' = eta (2 g - eta g') / 3 - 1, g'(0) = 0, g -> 1 / eta outside.
    def slope(eta, g):
        return np.stack([g[1], eta * (2 * g[0] - eta * g[1]) / 3 - 1])

    eta = np.linspace(0, 8, 400)
    guess = np.stack([1 / np.maximum(eta, 0.8), np.zeros_like(eta)])
    found = solve_bvp(slope, lambda a, b: np.array([a[1], b[0] - 1 / 8]), eta, guess, tol=1e-8)
    assert found.success
    graetz = 1e4
    _, from_salt = wall_rise(1000.0, graetz, 1.0, 15.0)
    for i in (20, 40, 60):
        x = CHANNEL_HEIGHTS[i] / graetz
        assert from_salt[i] == pytest.approx(found.y[0, 0] * (x / 8) ** (2 / 3) - x, rel=0.05), i


def test_short_channel_is_cooler_than_a_developed_one():
    long, short = (wall_rise(2000.0, g, 1.3, 15.0)[1].max() for g in (1.0, 300.0))
    assert short < 0.6 * long


def test_axial_shape_has_mean_one_and_the_peak():
    shape, risen = axial_shape(np.array([1.0, 1.3, 1.5]))
    assert shape.max(axis=-1) == pytest.approx([1.0, 1.3, 1.5], rel=1e-3)
    assert np.trapezoid(shape, CHANNEL_HEIGHTS, axis=-1) == pytest.approx(1, abs=1e-3)
    assert risen[:, 0] == pytest.approx(0, abs=1e-12) and risen[:, -1] == pytest.approx(1)


def test_msre_channel_against_its_design_reports():
    # ORNL-TM-378, table 5: mean graphite at most 62.5 F (34.7 K) above the salt beside it at 10 MW,
    # from the developed laminar formula with k = 3.21 Btu/(h ft F); 6 % of the heat in the graphite.
    # Peak power 31 kW/l and channel 1.2 x 0.4 in with round ends of 0.2 in: ORNL-TM-728.
    power, share = 31e6, 0.06 / 0.94
    area = (1.2 * 0.4 - (4 - np.pi) * 0.2**2) * 0.0254**2
    diameter = (4 * area / np.pi) ** 0.5
    wall_heat = share * power * area / (np.pi * diameter)
    solid = 2.4  # K, their mean of a cylinder and a slab

    a, b = wall_over_mean(949.0, 2.93)
    old = 3.21 * 1.7307
    rise = a * wall_heat * diameter / old + b * power * diameter**2 / old + solid
    assert rise == pytest.approx(34.7, rel=0.25)
    assert rise == pytest.approx(41.7, abs=0.2)  # our own number, quoted in paper 5, section 3.1

    # with the conductivity used here, 1.0 W/(m K), and flow that is still developing
    axial = 1.4
    a, b = wall_rise(949.0, 185.0, axial, 16.27)
    rise = (a * wall_heat * diameter + b * power * diameter**2).max() / axial + solid
    assert rise == pytest.approx(78, abs=1)  # our own number, quoted in paper 5, section 3.1
