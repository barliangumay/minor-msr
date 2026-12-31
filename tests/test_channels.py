"""Parallel channels with one pressure drop: flow split, bypass and heating."""

import numpy as np
import pytest

from minor.thermal.channels import Channel, split_flow


def test_identical_channels_share_the_flow_equally():
    one = Channel(count=10, area=2e-4, diameter=0.015, length=1.7)
    flows, drop = split_flow(5e-4, [one, one], density=2000.0, viscosity=[8e-3, 8e-3])
    assert flows == pytest.approx([2.5e-4, 2.5e-4])
    # laminar: 32 mu L v / D^2
    assert drop == pytest.approx(32 * 8e-3 * 1.7 * (2.5e-4 / 10 / 2e-4) / 0.015**2)


def test_a_bypass_takes_flow_from_the_core():
    core = Channel(count=1000, area=2e-4, diameter=0.015, length=1.7)
    bypass = Channel(count=1, area=1e-2, diameter=0.03, length=1.7, loss=5.0)
    (in_core, around), drop = split_flow(0.03, [core, bypass], 2000.0, [8e-3, 8e-3])
    assert in_core + around == pytest.approx(0.03)
    assert 0 < around < in_core
    assert bypass.pressure_drop(around, 2000.0, 8e-3) == pytest.approx(drop)
    assert core.pressure_drop(in_core, 2000.0, 8e-3) == pytest.approx(drop)


def test_a_hotter_channel_takes_more_flow():
    one = Channel(count=10, area=2e-4, diameter=0.015, length=1.7)
    flows, _ = split_flow(5e-4, [one, one], 2000.0, viscosity=[8e-3, 6e-3])
    assert flows[1] / flows[0] == pytest.approx(8 / 6)


def test_turbulent_drop_rises_faster_than_laminar():
    one = Channel(count=1, area=1e-4, diameter=0.01, length=1.0)
    slow = one.pressure_drop(1e-3, 2000.0, 1e-3)  # Re = 20000
    fast = one.pressure_drop(2e-3, 2000.0, 1e-3)
    assert fast / slow == pytest.approx(2**1.75, rel=1e-6)


@pytest.mark.parametrize("total", [0.0, -1.0, np.nan])
def test_no_or_reversed_flow_is_rejected(total):
    one = Channel(count=1, area=1e-4, diameter=0.01, length=1.0)
    with pytest.raises(ValueError, match="flow"):
        split_flow(total, [one], 2000.0, [8e-3])


def test_reversed_flow_in_a_channel_is_rejected():
    one = Channel(count=1, area=1e-4, diameter=0.01, length=1.0)
    with pytest.raises(ValueError, match="flow"):
        one.pressure_drop(-1e-4, 2000.0, 8e-3)
