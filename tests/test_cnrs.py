"""CNRS benchmark, steps 0.1 to 0.3, against the spread of all participating codes.

Moltres (Park and Munk 2022, Annals of Nuclear Energy 173, 109111) is an independent diffusion
code with a standard vacuum condition; it gives 465.6 pcm for step 0.2.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "validation" / "cnrs"))

from run import run  # noqa: E402


def test_cnrs_phase_0():
    r = run(200)
    assert 353.7 <= r["reactivity_pcm"] <= 578.1  # lowest and highest participating code
    assert r["reactivity_pcm"] == pytest.approx(465.6, abs=2.0)  # Moltres
    for name in ("ux_BB", "uy_AA", "fiss_dens_AA", "T_AA", "T_BB"):
        ours, band = r[name]
        assert ours <= band, name
