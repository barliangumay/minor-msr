from pathlib import Path

import pytest

from minor.adapters.openmc_msre import load_spec, salt_weight_percent
from minor.adapters.openmc_smr import (
    LAYERS,
    RINGS,
    cell_model,
    core_model,
    core_profiles,
    enriched,
    with_pitch,
)


def uranium_share(spec):
    percent = salt_weight_percent(spec)
    return percent["U235"] / (percent["U235"] + percent["U238"])


def test_enrichment_changes_only_the_uranium_isotopes():
    spec = load_spec()
    new = enriched(spec, 0.1975)
    assert uranium_share(new) == pytest.approx(0.1975)
    assert salt_weight_percent(new)["Li"] == salt_weight_percent(spec)["Li"]
    assert uranium_share(spec) < 0.32  # the input is not modified
    assert "U234" in spec["salt"]["uranium_mass_kg"]


@pytest.mark.parametrize("bad", [0.0, 0.2, -0.1])
def test_enrichment_must_stay_low_enriched(bad):
    with pytest.raises(ValueError, match="enrichment"):
        enriched(load_spec(), bad)


@pytest.mark.parametrize("bad", [0.0, 0.8])
def test_salt_fraction_must_fit_the_cell(bad):
    pytest.importorskip("openmc")
    with pytest.raises(ValueError, match="salt fraction"):
        cell_model(load_spec(), bad)


def test_cell_channel_has_the_requested_area():
    pytest.importorskip("openmc")
    import numpy as np

    spec = load_spec()
    geometry = cell_model(spec, 0.3).geometry
    half = spec["stringer_width"] / 2
    points = (np.arange(200) + 0.5) / 200 * 2 * half - half
    salt = sum(geometry.find((x, y, 0))[-1].fill.name == "salt" for x in points for y in points)
    assert salt / 200**2 == pytest.approx(0.3, rel=0.01)


def test_core_has_lattice_reflector_and_vacuum():
    pytest.importorskip("openmc")
    spec = load_spec()
    geometry = core_model(spec, 0.2, diameter=300.0).geometry
    pitch = spec["stringer_width"]

    def at(x, z):
        return geometry.find((x, 0, z))[-1].fill.name

    assert at(0, 0) == "salt" and at(pitch / 2, 0) == "graphite"
    assert at(160, 0) == "graphite" and at(0, 160) == "graphite"  # reflector
    assert not geometry.find((201, 0, 0))  # beyond the reflector


def test_pitch_changes_only_the_lattice():
    spec = load_spec()
    assert with_pitch(spec, 9.0)["stringer_width"] == 9.0
    assert spec["stringer_width"] < 6
    with pytest.raises(ValueError, match="pitch"):
        with_pitch(spec, 0.0)


class _Tallies:
    """A statepoint whose tallies follow a known shape, exact in every ring and layer."""

    def __init__(self, half, power, fast):
        import numpy as np

        n = 60  # points per bin for the bin integrals
        edges = np.linspace(0, half, RINGS * n + 1)
        r = (edges[1:] + edges[:-1]) / 2
        z = (np.arange(2 * LAYERS * n) + 0.5) / n * half / LAYERS - half
        area = np.pi * np.diff(edges**2) * half / LAYERS / n
        self.values = {}
        for name, shape in (("power", power), ("fast", fast)):
            field = shape(r[None, :] / half, z[:, None] / half) * area
            self.values[name] = field.reshape(2 * LAYERS, n, RINGS, n).sum(axis=(1, 3))

    def get_tally(self, name):
        return type("Tally", (), {"mean": self.values[name].reshape(-1, 1, 1)})()


def test_profiles_recover_a_known_peak():
    import numpy as np
    from scipy.special import j0

    def shape(r, z):
        return j0(1.8 * r) * np.cos(1.2 * z)

    fine = np.linspace(0, 1, 2001)
    mean = np.trapezoid(2 * fine * j0(1.8 * fine), fine) * np.sin(1.2) / 1.2
    found = core_profiles(_Tallies(150.0, shape, lambda r, z: 5 * shape(r, z)), 300.0)
    assert found["power_peak"] == pytest.approx(1 / mean, rel=0.01)
    assert found["power_radial"] == pytest.approx(np.sin(1.2) / 1.2 / mean, rel=0.01)
    assert found["fast_flux"] == pytest.approx(5 / mean / 1.602176634e-19, rel=0.01)


def test_every_point_of_a_core_with_rods_is_in_one_cell(monkeypatch):
    """`&=` on a region once put the graphite of the reflector over the rods, and k changed from run to run."""
    pytest.importorskip("openmc")
    monkeypatch.syspath_prepend(str(Path(__file__).parent.parent / "studies" / "minor_smr_integral"))
    from rods import GUIDES, WARM, places
    from surroundings import model

    spots = places()
    models = [model(WARM, spots[:count], guides=(spots, *GUIDES[guide])) for guide in GUIDES for count in (0, 5)] + [model(WARM, spots)]
    models.append(core_model(load_spec(), 0.1, 200, rod=(5.0, -20.0)))
    for built in models:
        cells = built.geometry.root_universe.cells.values()
        for middle in (0.0, spots[0][0]):  # the rod of core_model is on the axis, the first of the six is not
            for x in (0.0, 5.05, 5.3, 5.55, 5.65, 9.0):
                for z in (-50.0, 0.1, 50.0):
                    found = [c.id for c in cells if (middle + x, 0.0, z) in c.region]
                    assert len(found) == 1, (middle + x, z, found)
