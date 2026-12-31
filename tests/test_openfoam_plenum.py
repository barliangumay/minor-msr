"""Step 10h: the OpenFOAM case of the lower plenum and what is read from it (no OpenFOAM here)."""

import numpy as np
import pytest

from minor.adapters import openfoam_plenum as plenum

SHAPE = plenum.Plenum(core_radius=2.0, height=0.2, barrel=0.01, gap=0.05, downcomer=0.5, channels=0.02)


def test_resistance_gives_the_core_pressure_drop():
    d = plenum.darcy(SHAPE, drop=2282.0, flow=0.55, density=2256.0, viscosity=0.0094)
    speed = 0.55 / (np.pi * 4.0)
    assert d * 0.0094 * speed * 0.02 == pytest.approx(2282.0)


def test_inflow_profile_is_weighted_by_ring_area():
    radius = np.array([0.5, 1.5])
    area = np.array([1.0, 3.0])
    share = plenum.relative(radius, np.array([2.0, 1.0]), area)
    np.testing.assert_allclose(share, [2 / 1.25 - 1, 1 / 1.25 - 1])


def test_mesh_has_the_wall_between_downcomer_and_core(tmp_path):
    plenum.write_case(tmp_path, SHAPE, flow=0.55, density=2256.0, viscosity=0.0094, drop=2282.0,
                      cell=0.02)
    mesh = (tmp_path / "system" / "blockMeshDict").read_text()
    assert mesh.count("hex (") == 5 and " core (" in mesh
    assert "DarcyForchheimer" in (tmp_path / "constant" / "fvOptions").read_text()


@pytest.mark.parametrize("name", ["core_radius", "height", "gap"])
def test_sizes_must_be_positive(name):
    with pytest.raises(ValueError, match=name):
        plenum.Plenum(**{**SHAPE.__dict__, name: 0.0})


def test_every_side_of_the_mesh_has_its_condition(tmp_path):
    """The barrel: below it in the plenum, beside the channels and beside the downcomer."""
    plenum.write_case(tmp_path, SHAPE, flow=0.55, density=2256.0, viscosity=0.0094, drop=2282.0,
                      cell=0.02)
    mesh = (tmp_path / "system" / "blockMeshDict").read_text()
    walls = mesh.split("walls { type wall; faces (")[1].split("); }")[0]
    # floor of 3 blocks, the underside of the barrel, the outer wall of the plenum, the outer side
    # of the channels, both sides of the downcomer
    assert walls.count("(") == 8


def test_reduction_reads_fluxes_of_the_outlet_and_pressure_of_the_downcomer():
    flow, share = 0.55, plenum.HALF_ANGLE / np.pi
    rings = np.diff(np.linspace(0, 2.0, 3) ** 2)  # two equal widths
    out = flow * share * rings * np.array([1.2, 1.0]) / (rings * [1.2, 1.0]).sum()
    def patch(name, values):
        return f"{name} {{ type calculated; value nonuniform List<scalar> {len(values)} ({' '.join(map(str, values))}); }}"
    phi = patch("inlet", [-flow * share]) + patch("outlet", list(out))
    centre = np.array([[2.03, 0, 0.49], [1.0, 0, 0.01]])  # downcomer, channels
    velocity = np.array([[0.0, 0, -1.0], [0, 0, 0.0]])
    found = plenum._reduce(SHAPE, flow, 2000.0, 0.02, centre, velocity, np.ones(2),
                           np.array([1.5, 0.0]), phi, 2282.0)
    assert found["plenum_pressure_drop"] == pytest.approx(2000 * (1.5 + 0.5) - 2282)
    assert found["flow_over_given"] == pytest.approx(1.0)
    mean = (rings * [1.2, 1.0]).sum() / rings.sum()
    np.testing.assert_allclose(found["relative_inflow"], np.array([1.2, 1.0]) / mean - 1)


def test_salt_that_turns_enters_across_the_wedge(tmp_path):
    plenum.write_case(tmp_path, SHAPE, flow=0.55, density=2256.0, viscosity=0.0094, drop=2282.0, cell=0.02, swirl=0.7)
    line = next(x for x in (tmp_path / "0" / "U").read_text().splitlines() if "inlet" in x)
    across, round_, down = (float(v) for v in line.split("(")[1].split(")")[0].split())
    assert (across, round_) == (0.0, 0.7) and down < 0
