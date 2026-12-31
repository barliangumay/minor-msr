"""Flow down a gap round a cylinder."""

import math

import numpy as np

from minor.design.circuit import friction
from minor.design.gap_flow import down_the_gap, flow, widths

RADIUS, HEIGHT, GAP, DENSITY, VISCOSITY, VOLUME = 2.8, 6.0, 0.0174, 2230.0, 0.0095, 0.6


def test_an_even_feed_gives_the_friction_of_a_channel():
    feeds = [(2 * math.pi * (i + 0.5) / 24, 0.05) for i in range(24)]
    found = flow(RADIUS, HEIGHT, widths(24, GAP, 0.0), feeds, VOLUME, DENSITY, VISCOSITY, feed_width=0.01)
    speed = VOLUME / (2 * math.pi * RADIUS * GAP)
    want = friction(DENSITY * speed * 2 * GAP / VISCOSITY) * (HEIGHT - 0.05) / (2 * GAP) * DENSITY * speed**2 / 2
    assert abs(found["pressure"].max() / want - 1) < 0.02
    assert np.allclose(found["leaves"], VOLUME / 24)


def test_six_pipes_even_out_and_the_wide_side_takes_more():
    feeds = [(math.pi / 3 * i, 0.3) for i in range(6)]
    middle = flow(RADIUS, HEIGHT, widths(72, GAP, 0.0), feeds, VOLUME, DENSITY, VISCOSITY, rows=30)
    assert abs(middle["leaves"].sum() - VOLUME) < 1e-9
    assert np.abs(middle["leaves"] / middle["leaves"].mean() - 1).max() < 0.1
    aside = flow(RADIUS, HEIGHT, widths(72, GAP, 0.005), feeds, VOLUME, DENSITY, VISCOSITY, rows=30)["leaves"]
    assert aside[0] > 1.2 * aside.mean() and aside[36] < 0.8 * aside.mean()


def test_friction_slows_salt_that_turns():
    slow = down_the_gap(0.01, 2.0, GAP, 4.0, DENSITY, VISCOSITY)  # so little that the friction is that of the way down
    factor = friction(DENSITY * 2.0 * 2 * GAP / VISCOSITY)
    assert abs(slow / (0.01 * math.exp(-factor * 4.0 / 4 / GAP)) - 1) < 0.005
    assert down_the_gap(2.0, 2.0, GAP, 4.0, DENSITY, VISCOSITY) / 2.0 < slow / 0.01  # faster salt loses a larger share
    assert down_the_gap(0.0, 2.0, GAP, 4.0, DENSITY, VISCOSITY) == 0.0
