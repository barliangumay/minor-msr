"""Assessment of MINOR-SMR cores and the stand-in for OpenMC."""

import numpy as np
import pytest

from minor.design.smr import assess, load_limits, target_keff, temperature_margin
from minor.design.surrogate import Kriging, pareto

DESIGN = {"salt_fraction": 0.15, "diameter": 400.0, "pitch": 10.0, "enrichment": 0.05}
CORE = {"power_peak": 2.3, "power_radial": 1.6, "fast_flux": 5e12}


def test_sizes_and_graphite_life_by_hand():
    out = assess(DESIGN, CORE)
    volume = np.pi / 4 * 4.0**3
    assert out["core_volume"] == pytest.approx(volume)
    assert out["power_density"] == pytest.approx(273 / volume)
    outside = 8.9e-9 * 273e6 + 0.2 * np.pi * 4
    assert out["salt_volume"] == pytest.approx(0.15 * volume + outside)
    assert out["graphite_life"] == pytest.approx(
        3e22 / (5e12 * 273 / volume * 0.75 * 365.25 * 86400)
    )
    assert out["u235_mass"] == pytest.approx(0.05 * out["uranium_mass"])
    # the salt of the OpenMC model: 2327.5 kg/m^3 with 4.495 % uranium
    assert out["uranium_mass"] == pytest.approx(104.6 * out["salt_volume"], rel=1e-3)
    assert out["channel_diameter"] == pytest.approx(2 * 10 * (0.15 / np.pi) ** 0.5)


def test_life_of_the_msbr():
    # ORNL-4541: 22.2 kW/l on average, 3.5e14 fast neutrons at the peak, about four years
    size = (4 * 1000 / 22.2 / np.pi) ** (1 / 3) * 100  # cm, a core of 1000 MW
    out = assess(DESIGN | {"diameter": size}, CORE | {"fast_flux": 3.5e14 / 22.2},
                 load_limits() | {"thermal_power": 1e9})
    assert out["graphite_life"] == pytest.approx(4, abs=0.5)


def test_a_weak_channel_can_hold_the_hottest_graphite():
    # turbulent in the hottest channel, laminar where the power is lower
    design = {"salt_fraction": 0.239, "diameter": 211.8, "pitch": 4.4, "enrichment": 0.083}
    core = {"power_peak": 1.78, "power_radial": 1.45, "fast_flux": 8.6e12}
    whole = assess(design, core)
    average = assess(design, core | {"power_peak": 1.78 / 1.45, "power_radial": 1.0})
    assert whole["reynolds"] > 5000
    assert whole["graphite_temperature"] >= average["graphite_temperature"] - 1
    assert whole["graphite_temperature"] > 1100
    assert 0.3 < whole["hottest_channel"] < 0.9


def test_laminar_core_by_an_independent_solution():
    # 312 cm core with channels of 1.03 cm; the review of 26 December solved the same energy balance
    # in physical units with its own program: 1021.3 K
    design = {"salt_fraction": 0.3513, "diameter": 312.3, "pitch": 1.541, "enrichment": 0.07105}
    core = {"power_peak": 1.90099, "power_radial": 1.50819, "fast_flux": 9.255e12}
    assert assess(design, core)["graphite_temperature"] == pytest.approx(1021.3, abs=0.5)


def test_heat_goes_with_the_channel_power():
    # laminar and far from the inlet effects of a changed Graetz number: compare with half the heat
    # and half the flow of the whole core
    design = {"salt_fraction": 0.12, "diameter": 470.0, "pitch": 6.0, "enrichment": 0.06}
    limits = load_limits()
    weak = assess(design, CORE, limits, channels=[0.5])
    half = assess(design, CORE, limits | {"thermal_power": limits["thermal_power"] / 2}, channels=[1])
    for key in ("wall_temperature", "graphite_temperature"):
        assert weak[key] == pytest.approx(half[key], abs=0.01), key


def test_single_channels_bracket_the_hottest():
    whole = assess(DESIGN, CORE)
    alone = [assess(DESIGN, CORE, channels=[w])["graphite_temperature"] for w in (1, 0.8, 0.5)]
    assert max(alone) <= whole["graphite_temperature"] + 1e-6
    worst = assess(DESIGN, CORE, channels=[whole["hottest_channel"]])
    assert worst["graphite_temperature"] == pytest.approx(whole["graphite_temperature"])


def test_hot_graphite_lies_above_the_wall_and_the_wall_above_the_salt():
    out = assess(DESIGN, CORE)
    assert load_limits()["outlet_temperature"] <= out["wall_temperature"]
    assert out["wall_temperature"] < out["graphite_temperature"]


def test_arrays_give_the_same_as_single_designs():
    many = {n: np.array([v, 1.1 * v]) for n, v in DESIGN.items()}
    core = {n: np.array([v, 1.05 * v]) for n, v in CORE.items()}
    both = assess(many, core)
    for i in range(2):
        one = assess({n: v[i] for n, v in many.items()}, {n: v[i] for n, v in core.items()})
        for name, value in one.items():
            assert both[name][i] == pytest.approx(value, rel=2e-3), name


def test_target_keff_adds_the_reserves():
    assert target_keff(load_limits()) == pytest.approx(1.0504, abs=1e-4)


def test_poor_salt_conductivity_makes_the_graphite_hotter():
    limits = load_limits()
    poor = assess(DESIGN, CORE, limits | {"salt_conductivity_factor": 0.75})
    good = assess(DESIGN, CORE, limits)
    assert poor["graphite_temperature"] > good["graphite_temperature"] + 1
    assert poor["core_volume"] == good["core_volume"]


def test_kriging_follows_a_smooth_function_and_knows_its_error():
    generator = np.random.default_rng(1)

    def truth(x):
        return np.sin(3 * x[:, 0]) + np.log(x[:, 1])

    x, new = (generator.uniform([0, 5], [1, 9], (n, 2)) for n in (50, 400))
    assert np.abs(Kriging(x, truth(x))(new) - truth(new)).max() < 0.01
    sigma = np.full(50, 0.05)
    noisy = Kriging(x, truth(x) + sigma * generator.standard_normal(50), sigma)
    assert noisy.error == pytest.approx(0.05, rel=0.35)  # what the noise leaves
    off = (noisy(new) - truth(new)) / noisy.deviation(new)
    assert 0.5 < np.sqrt(np.mean(off**2)) < 1.5


def test_kriging_of_a_constant():
    x = np.random.default_rng(3).uniform(0, 1, (30, 2))
    assert Kriging(x, np.full(30, 2.1))(x[:3] / 2) == pytest.approx(2.1)
    assert Kriging(x, np.zeros(30))(x[:3] / 2) == pytest.approx(0)


def test_left_out_error_is_that_of_a_refit():
    generator = np.random.default_rng(2)
    x, y = generator.uniform(0, 1, (30, 2)), generator.standard_normal(30)
    x[:4] = [[0, 0], [1, 1], [0, 1], [1, 0]]  # keep the scaling the same without point 9
    fit = Kriging(x, y)
    without = Kriging(np.delete(x, 9, 0), np.delete(y, 9), shape=fit.shape)
    assert fit.left_out[9] == pytest.approx(y[9] - without(x[9:10])[0], rel=1e-6)


def test_too_few_points_are_refused():
    with pytest.raises(ValueError, match="points"):
        Kriging(np.zeros((5, 4)), np.zeros(5))


def test_pareto_front():
    costs = [[1, 5], [2, 2], [5, 1], [3, 3], [2, 2.5]]
    assert pareto(costs).tolist() == [True, True, True, False, False]


NARROW = {"salt_fraction": 0.3513, "diameter": 312.3, "pitch": 1.541, "enrichment": 0.07105}
NARROW_CORE = {"power_peak": 1.90099, "power_radial": 1.50819, "fast_flux": 9.255e12}


def test_less_flow_in_a_channel_heats_its_salt():
    limits = load_limits()
    out = assess(NARROW, NARROW_CORE, limits | {"channel_flow_share": 0.9})
    planned = assess(NARROW, NARROW_CORE, limits)
    assert out["velocity"] == pytest.approx(0.9 * planned["velocity"])
    # laminar: the salt leaves hotter by a ninth of its 111 K rise, the hottest graphite lies a
    # little before the end, and slower salt lets the warm layer at the wall grow
    rise = out["graphite_temperature"] - planned["graphite_temperature"]
    assert 0.8 * 111.1 / 9 < rise < 1.25 * 111.1 / 9


def test_margin_adds_independent_doubts():
    limits = load_limits()
    none = {n: 0.0 for n in limits if n.endswith("_doubt")}
    assert len(none) == 4
    assert temperature_margin(NARROW, NARROW_CORE, limits | none) == pytest.approx(0)
    single = [float(temperature_margin(NARROW, NARROW_CORE, limits | none | {n: limits[n]}))
              for n in none]
    assert min(single) > 0
    whole = float(temperature_margin(NARROW, NARROW_CORE, limits))
    assert whole == pytest.approx(np.hypot.reduce(single))
    assert max(single) < whole < sum(single)


def test_a_given_loop_volume_replaces_the_scaled_one():
    limits = load_limits()
    design = {"salt_fraction": 0.1877, "diameter": 458.5, "pitch": 2.123, "enrichment": 0.05767}
    core = {"power_peak": 2.0, "power_radial": 1.5, "fast_flux": 1e13}
    scaled = assess(design, core, limits)
    given = assess(design, core, limits | {"loop_volume": 5.0})
    old = limits["loop_volume_per_power"] * limits["thermal_power"]
    assert given["salt_volume"] == pytest.approx(scaled["salt_volume"] - old + 5.0)
    assert given["graphite_temperature"] == scaled["graphite_temperature"]
