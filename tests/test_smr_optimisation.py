"""The search over MINOR-SMR cores, on made-up neutronics with a known answer."""

import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

STUDY = Path(__file__).parents[1] / "studies" / "minor_smr_optimisation"


@pytest.fixture(scope="module")
def run():
    # other studies have a run.py too
    before = {name: sys.modules.pop(name, None) for name in ("run", "sample")}
    sys.path.insert(0, str(STUDY))
    try:
        import run as module
        yield module
    finally:
        sys.path.remove(str(STUDY))
        for name, old in before.items():
            sys.modules.pop(name, None)
            if old is not None:
                sys.modules[name] = old


def made_up(count=80):
    generator = np.random.default_rng(4)
    f, d = generator.uniform(0.06, 0.4, count), generator.uniform(200, 600, count)
    p, e = generator.uniform(1.5, 8, count), np.exp(generator.uniform(-4.2, -1.62, count))
    keff = 1 / (0.87 - 0.12 * np.log(e / 0.05) + 1.5 * (100 / (d + 40)) ** 2)
    return [
        {"stage": "first", "number": i, "salt_fraction": f[i], "diameter": d[i], "pitch": p[i],
         "enrichment": e[i], "keff": keff[i], "keff_sigma": 1e-3,
         "salt_coefficient": -4e-5, "salt_coefficient_sigma": 1e-5,
         "total_coefficient": -8e-5 + 6e-4 * max(f[i] - 0.2, 0), "total_coefficient_sigma": 1e-5,
         "power_peak": 2.1, "power_radial": 1.6, "fast_flux": 1.2e13}
        for i in range(count)
    ]


def test_enrichment_makes_the_core_critical(run):
    fits = run.Neutronics(made_up())
    design = {"salt_fraction": np.array([0.15]), "diameter": np.array([450.0]), "pitch": np.array([9.0])}
    e = fits.enrichment(design, 1.044)
    expected = 0.05 * np.exp((0.87 + 1.5 * (100 / 490) ** 2 - 1 / 1.044) / 0.12)
    assert e[0] == pytest.approx(expected, rel=1e-3)
    assert np.isnan(fits.enrichment(design, 3.0)[0])  # out of reach
    assert np.isnan(fits.enrichment(design, 0.5)[0])  # below the lowest sampled enrichment


def test_picked_designs_meet_the_limits_and_lie_on_the_front(run):
    from minor.design.smr import load_limits

    fits, limits = run.Neutronics(made_up()), load_limits()
    designs, masks = run.search(fits, limits, points=(9, 25, 9))
    good = np.logical_and.reduce(list(masks.values()))
    assert 0 < good.sum() < good.size
    allowed = {n: v[good] for n, v in designs.items()}
    front = {n: v[run.front_of(allowed)] for n, v in allowed.items()}
    chosen = run.pick(front)
    assert set(chosen) == {"compact", "balanced", "long_life"}
    assert chosen["compact"]["core_volume"] == allowed["core_volume"].min()
    assert chosen["long_life"]["graphite_life"] >= 30
    long = allowed["graphite_life"] >= 30
    assert chosen["long_life"]["u235_mass"] == pytest.approx(allowed["u235_mass"][long].min())
    for row in chosen.values():
        assert row["graphite_temperature"] <= limits["graphite_temperature_limit"]
        assert row["channel_diameter"] >= limits["channel_diameter_limit"]


def test_every_limit_removes_what_breaks_it(run):
    from minor.design.smr import load_limits

    fits = run.Neutronics(made_up())
    limits = load_limits() | {"salt_velocity_limit": 0.5}
    out, masks = run.search(fits, limits, points=(120, 9, 7))
    expected = {
        "total coefficient negative":
            out["total_coefficient"] + 2 * out["total_coefficient_deviation"] < 0,
        "salt coefficient negative":
            out["salt_coefficient"] + 2 * out["salt_coefficient_deviation"] < 0,
        "graphite temperature": out["graphite_temperature"] <= 1023.15,
        "channel diameter": out["channel_diameter"] >= 1.016,
        "salt velocity": out["velocity"] <= 0.5,
        "graphite life of 4 years": out["graphite_life"] >= 4,
    }
    assert set(masks) == set(expected)
    for name, mask in masks.items():
        assert (mask == expected[name]).all(), name
    # and the made-up cores do break these
    for name in ("salt velocity", "graphite temperature", "total coefficient negative"):
        assert 0 < masks[name].sum() < masks[name].size, name
    value, noise = out["total_coefficient"], out["total_coefficient_deviation"]
    unsure = (value < 0) & (value + 2 * noise > 0)
    assert unsure.any() and not masks["total coefficient negative"][unsure].any()
    assert out["salt_fraction"].max() == pytest.approx(limits["salt_fraction_limit"])


def test_changes_go_the_way_their_names_say(run):
    from minor.design.smr import load_limits

    limits, cases = load_limits(), run.changes(load_limits())
    assert cases["salt outlet 25 K lower"]["outlet_temperature"] == limits["outlet_temperature"] - 25
    assert cases["graphite limit 25 K lower"]["graphite_temperature_limit"] == pytest.approx(998.15)
    assert cases["fluence limit 25 % lower"]["graphite_fluence_limit"] == pytest.approx(2.25e22)
    assert cases["channels 25 % wider at least"]["channel_diameter_limit"] == pytest.approx(1.27)
    assert cases["reserve +0.05 in keff"]["other_reserve"] == pytest.approx(0.0625)


def test_end_of_the_sampled_range_is_named(run):
    fits = run.Neutronics(made_up())
    row = {"salt_fraction": 0.2, "diameter": 400.0, "pitch": fits.range["pitch"][0], "enrichment": 0.05}
    assert run.at_range_end(fits, row) == ["pitch"]


@pytest.mark.skipif(not (STUDY / "verified.toml").exists(), reason="study not run")
def test_recorded_designs_hold_in_openmc():
    fitted = tomllib.loads((STUDY / "results.toml").read_text())["design"]
    verified = tomllib.loads((STUDY / "verified.toml").read_text())
    for name, design in fitted.items():
        found = verified[name]
        assert found["keff"][0] == pytest.approx(verified["target_keff"], abs=0.01), name
        for key in ("salt_coefficient", "total_coefficient"):
            assert found[key][0] + 2 * found[key][1] < 0, (name, key)
        assert found["graphite_life"] == pytest.approx(design["graphite_life"], rel=0.10), name
        assert found["graphite_temperature"] == pytest.approx(
            design["graphite_temperature"], abs=10), name


@pytest.mark.skipif(not (STUDY / "verified.toml").exists(), reason="study not run")
def test_recorded_designs_follow_from_the_code(run):
    from minor.design.smr import assess, load_limits

    limits = load_limits()
    recorded = tomllib.loads((STUDY / "results.toml").read_text())
    fits = run.Neutronics(run.load_samples())
    for name, design in recorded["design"].items():
        inputs = {n: np.array([design[n]]) for n in run.NAMES}
        out = assess(inputs, fits(inputs), limits)
        for key in ("core_volume", "u235_mass", "graphite_life"):
            assert out[key][0] == pytest.approx(design[key], rel=3e-3), (name, key)
        assert out["graphite_temperature"][0] == pytest.approx(
            design["graphite_temperature"], abs=1), name
        # the inputs are rounded to four digits
        assert design["graphite_temperature"] <= limits["graphite_temperature_limit"] + 0.5, name
        assert recorded["margin"][name]["at_range_end"] == [], name
