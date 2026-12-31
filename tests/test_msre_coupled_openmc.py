"""The recorded OpenMC coupled run against the diffusion one."""

import tomllib
from pathlib import Path

VALIDATION = Path(__file__).parents[1] / "validation"


def test_power_defect_agrees_with_diffusion_within_three_sigma():
    path = VALIDATION / "msre_coupled_openmc" / "results.toml"
    r = tomllib.loads(path.read_text(encoding="utf-8"))
    value, sigma = r["power_defect"]
    assert value > 0 and abs(value - r["power_defect_diffusion"]) < 3 * sigma
