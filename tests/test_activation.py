import math

import pytest

from minor.design import activation as a


def test_precursors_decay_in_core_when_they_do_not_leave():
    # nothing lost outside: all decays of a fast group happen in the core, born / core volume
    flow, core = 0.6, 30.0
    assert a.precursors(1e10, 50.0, core, 10.0, flow) * flow * core == pytest.approx(1e10, rel=1e-3)


def test_all_precursors_decay_somewhere_in_the_loop():
    born, decay, core, loop, flow = 1e10, 0.1, 30.0, 10.0, 0.6
    start = a.precursors(born, decay, core, loop, flow)
    assert start * flow * core + a.between(start, decay, 0, loop) * flow * loop == pytest.approx(born)


def test_long_lived_activity_reaches_the_rate_of_production():
    flow, loop = 0.3, 40.0
    assert a.leaving(1e12, 1e-6, 5.0, loop, flow) * flow * loop == pytest.approx(1e12, rel=1e-3)


def test_short_lived_activity_is_what_one_pass_leaves():
    decay = 1.0
    assert a.leaving(1e12, decay, 5.0, 60.0, 0.3) == pytest.approx(1e12 / 0.3 * (1 - math.exp(-5)) / 5)


def test_thin_pipe_is_a_line_source():
    photon = [(1.0, 1e-9, 0.1, 1e-11)]
    line = 1e9 * math.pi * 0.01**2  # Bq per m
    flux = line / (4 * 1.0) / 1e4  # per cm^2 and s at 1 m from an endless line
    assert a.beside_pipe(1e9, photon, 0.01, 1.0) == pytest.approx(flux * 1e-11 * 3600, rel=0.05)


def test_more_concrete_gives_less_dose():
    photon = [(1.0, 0.07, 0.09, 1.4e-11)]
    assert a.behind_wall(1e10, photon, 1.0) > 100 * a.behind_wall(1e10, photon, 2.0)


def test_view_up_a_gap():
    assert a.through_gap(0.0, 5.0, 300.0, 1000) == pytest.approx((math.pi * 25 / 300) ** 2)
    # a flat slit that is bent round the rod: far fewer pairs see each other, and fewer still in a thinner one
    wide, thin = a.through_gap(5.0, 0.4, 300.0, 400_000), a.through_gap(5.0, 0.2, 300.0, 400_000)
    assert wide / thin == pytest.approx(2**2.5, rel=0.05)
