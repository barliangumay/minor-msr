import math

import numpy as np
import pytest

from minor.design.creep import CreepLaw
from minor.design.revolved import Body, Mesh, intensity

E, NU, ALPHA, K = 180e9, 0.3, 1.5e-5, 20.0


def cylinder(a=1.0, b=1.2, long=0.2, along=4, through=6):
    mesh = Mesh()
    sides = mesh.block(lambda u, v: (a + (b - a) * v, long * u), np.linspace(0, 1, along + 1), through, "wall")
    return Body(mesh), sides


def nodes_at(body, way, value):
    return [(int(i), way) for i in np.flatnonzero(np.abs(body.x[:, way] - value) < 1e-9)]


def test_thick_cylinder_under_pressure():
    body, sides = cylinder()
    body.stiffen(E, nodes_at(body, 1, 0.0) + nodes_at(body, 1, 0.2))
    found = body.stress(body.pressure(sides["inner"], 1e6, np.array([0.0, 0.1])))
    r = body.at[..., 0]
    hoop = 1e6 / (1.2**2 - 1) * (1 + 1.44 / r**2)
    assert found[..., 2] == pytest.approx(hoop, rel=2e-3)
    assert body.section(found).mean[0, 2] == pytest.approx(1e6 * 1.0 / 0.2, rel=5e-3)


def test_heat_through_a_cylinder_and_its_stress():
    body, sides = cylinder(long=3.0, along=30)
    matrix, load = body.heat(K, [(sides["inner"], 1e9, 900.0), (sides["outer"], 1e9, 860.0)], [])
    from scipy.sparse.linalg import spsolve

    kelvin = body.at_points(spsolve(matrix, load))
    assert kelvin == pytest.approx(900 - 40 * np.log(body.at[..., 0]) / math.log(1.2), abs=0.01)
    body.stiffen(E, nodes_at(body, 1, 0.0)[:1])
    free = np.zeros((*kelvin.shape, 4))
    free[..., :3] = (ALPHA * (kelvin - 300))[..., None]
    state = body.stress(np.zeros(2 * body.size), free)
    middle = 15 * 6  # first cell of a column far from both ends
    log = math.log(1.2)
    r = body.at[middle, 0, 0]
    hoop = E * ALPHA * 40 / 2 / (1 - NU) / log * (-math.log(1.2 / r) - 1 / 0.44 * (1 + 1.44 / r**2) * log + 1)
    assert state[middle, 0, 2] == pytest.approx(hoop, rel=0.02)


def joined(along=60, through=4):
    """Cylinder of 2 m radius and 40 mm with a half sphere of the same thickness."""
    mesh, a, t = Mesh(), 2.0, 0.04
    grow = np.linspace(0, 1, along + 1)
    ball = mesh.block(lambda u, v: ((a + t * v) * math.sin(u * math.pi / 2), -(a + t * v) * math.cos(u * math.pi / 2)), 1 - (1 - grow) ** 1.5, through, "head")
    tube = mesh.block(lambda u, v: (a + t * v, 3 * u), grow**1.5, through, "wall")
    body = Body(mesh)
    body.stiffen(E, nodes_at(body, 1, 3.0) + nodes_at(body, 0, 0.0))
    push = body.pressure(ball["inner"], 1e6, np.array([0.0, 0.0]))
    far = np.array([0.0, 1.5])
    return body, body.stress(push + body.pressure(tube["inner"], 1e6, far))


def test_half_sphere_on_a_cylinder():
    body, stress = joined()
    state = body.section(stress)
    head, wall = body.names == "head", body.names == "wall"
    mean = 2.02
    top = np.flatnonzero(head)[0]
    assert state.mean[top, 2] == pytest.approx(1e6 * mean / 2 / 0.04, rel=0.02)
    far = np.flatnonzero(wall)[np.argmin(np.abs(body.along[wall] * 3 - 1.5))]
    assert state.mean[far, 2] == pytest.approx(1e6 * 2.0 / 0.04, rel=0.02)
    # two shells of one thickness: shear p / 8 beta at the joint, moment p / 8 beta^2 exp(-x) sin(x), most at x = pi / 4
    beta = (3 * (1 - NU**2)) ** 0.25 / math.sqrt(mean * 0.04)
    moment = 1e6 / 8 / beta**2 * math.exp(-math.pi / 4) * math.sin(math.pi / 4)
    near = np.flatnonzero(wall)[body.along[wall] * 3 < 1.0]
    assert np.abs(state.bending[near, 1]).max() == pytest.approx(6 * moment / 0.04**2, rel=0.05)


def test_creep_of_a_thin_ring_under_even_stress():
    body, sides = cylinder(a=1.0, b=1.01, through=2)
    body.stiffen(E, nodes_at(body, 1, 0.0)[:1])
    law = CreepLaw(1e-50, 5.0, 0.0, 0.0, (20000.0, 0.0, 0.0), 0.0)
    load = body.pressure(sides["inner"], 1e6, np.array([0.0, 0.1]))
    kelvin = np.full(body.volume.shape, 900.0)
    free = np.zeros((*kelvin.shape, 4))
    found = body.creeps(load, free, kelvin, law, 1e7)
    hoop = 1e6 * 1.0 / 0.01
    assert found["creep"][..., 2].mean() == pytest.approx(1e-50 * hoop**5 * 1e7, rel=0.05)
    assert found["damage"].mean() == pytest.approx(1e7 / 3600 / 10 ** (20000 / 900 - 20), rel=1e-6)


def test_intensity_is_the_largest_difference():
    assert intensity(np.array([3.0, 1.0, -2.0, 0.0])) == pytest.approx(5.0)
    assert intensity(np.array([0.0, 0.0, 0.0, 2.0])) == pytest.approx(4.0)


def test_the_drawn_head_is_too_flat_and_the_deeper_one_is_not():
    import tomllib
    from pathlib import Path

    study = tomllib.loads((Path(__file__).parents[1] / "studies/minor_smr_integral/vessel_joints.toml").read_text(encoding="utf-8"))
    assert study["depth_25"]["vessel"]["load"]["head"]["with_bending_used"] > 2
    for body in ("vessel", "opening"):
        for row in study["changed"][body]["load"].values():
            assert max(row["mean_used"], row["with_bending_used"]) <= 1
