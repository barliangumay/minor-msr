"""Mesh and evaluation of the pipe mouth in the gap, without OpenFOAM."""

import math

import numpy as np
import pytest

from minor.adapters.openfoam_mouth import Mouth, mesh, reduce, write_case


def _faces(text: str, name: str) -> int:
    line = next(x for x in text.splitlines() if x.strip().startswith(name + " {"))
    return line.split("faces (")[1].count("(")


def test_the_groove_adds_blocks_only_at_the_top_and_carries_the_mouth():
    plain, wide = Mouth(2.9, 1.2, 0.0174, 0.16), Mouth(2.9, 1.2, 0.0174, 0.16, groove=0.06, slant=60)
    a, b = mesh(plain, 0.03, 4), mesh(wide, 0.03, 4)
    assert (a.count("hex ("), b.count("hex (")) == (12, 21)
    for text in (a, b):
        assert _faces(text, "inlet") == 1 and _faces(text, "outlet") == 3
        assert _faces(text, "left") == _faces(text, "right")
    assert _faces(a, "vessel") == _faces(b, "vessel") == 12


def test_the_mouth_keeps_flow_and_speed_when_slanted(tmp_path):
    straight, slanted = Mouth(2.9, 1.2, 0.0174, 0.16), Mouth(2.9, 1.2, 0.0174, 0.16, slant=60)
    assert math.prod(straight.mouth) == pytest.approx(math.pi * 0.08**2)
    assert math.prod(slanted.mouth) == pytest.approx(2 * math.pi * 0.08**2)
    write_case(tmp_path, slanted, 0.1, 2230.0, 0.0095, 0.03, 4, 10)
    line = next(x for x in (tmp_path / "0" / "U").read_text().splitlines() if "inlet" in x)
    along, through, _ = (float(v) for v in line.split("(")[1].split(")")[0].split())
    assert through * math.prod(slanted.mouth) == pytest.approx(0.1)
    assert math.hypot(along, through) == pytest.approx(0.1 / math.pi / 0.08**2)


def test_a_uniform_stream_has_its_own_speed_and_no_loss():
    shape, cell = Mouth(0.6, 0.6, 0.02, 0.15), 0.1
    x, y, z = (a.ravel() for a in np.meshgrid(np.arange(6) * cell + 0.05, [0.005, 0.015], -np.arange(6) * cell - 0.05, indexing="ij"))
    centre = np.column_stack([x, y, z])
    flow = math.pi * 0.075**2  # 1 m/s in the pipe
    row = reduce(shape, flow, 1000.0, cell, centre, np.tile([0.0, 0.0, -1.0], (len(x), 1)), np.ones(len(x)), np.zeros(len(x)))
    assert np.allclose(row["speed"], 1.0) and row["loss"] == pytest.approx(0.0, abs=1e-6)
    turning = reduce(shape, flow, 1000.0, cell, centre, np.tile([0.5, 0.0, -1.0], (len(x), 1)), np.ones(len(x)), np.zeros(len(x)))
    assert row["round_the_vessel"] == 0.0 and turning["round_the_vessel"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        Mouth(0.6, 0.6, 0.02, 0.1, slant=85)
