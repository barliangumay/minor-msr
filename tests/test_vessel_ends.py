import math

import pytest

from minor.design import vessel_ends as v


def test_half_sphere_needs_the_wall_of_a_sphere():
    found = v.dished_head(4e5, 2.8, 2.8, 2e7, knuckle_share=1.0)
    assert found["crown"] == pytest.approx(2.8)
    assert found["needed"] == pytest.approx(4e5 * 2.8 / 2 / 2e7, rel=0.01)


def test_flat_cover_has_the_stress_of_the_plate_formula():
    thick = v.flat_cover(5e4, 2.8, 1e8)
    assert 3 * 3.3 / 8 * 5e4 * 2.8**2 / thick**2 == pytest.approx(1e8)


def test_even_temperature_gives_no_stress_and_a_step_gives_the_known_one():
    assert v.hot_edge(lambda x: 800.0, 2.8, 0.059, 1.8e11, 1.5e-5)["equivalent"] < 1e3
    # a step of dT: free ends would part by R a dT; hoop stress E a dT / 2 at the step
    step = v.hot_edge(lambda x: 100.0 if x > 0 else 0.0, 2.8, 0.059, 1.8e11, 1.5e-5)
    assert step["hoop"] == pytest.approx(1.8e11 * 1.5e-5 * 100 / 2, rel=0.03)


def test_change_of_slope():
    # Timoshenko: a kink of g K/m bends the wall with 0.353 E a g sqrt(R t) for nu = 0.3
    found = v.hot_edge(lambda x: 200 * max(x, 0.0), 2.8, 0.059, 1.8e11, 1.5e-5)
    assert found["bending"] == pytest.approx(0.353 * 1.8e11 * 1.5e-5 * 200 * math.sqrt(2.8 * 0.059), rel=0.03)


def test_ring_and_opening():
    assert v.ring_twist(2 * math.pi * 1e5, 3.0, 0.2, 0.3, 0.5) == pytest.approx(6 * 1e5 / 3 * 0.2 * 3 / 0.3 / 0.25)
    assert v.opening(0.15, 0.06, 0.05)["to_add"] == pytest.approx(0.15 * 0.05 - 0.15 * 0.01)
