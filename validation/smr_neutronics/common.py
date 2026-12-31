"""Design point of MINOR-SMR, its homogenisation regions and the power mesh of the core."""

import tomllib
from importlib.resources import files

import numpy as np

REFLECTOR = 50.0  # cm
RINGS, LAYERS = 10, 10  # of the power mesh, over the whole core
ROD_RADIUS = 3 * 279.25 / 70  # cm, three cells of the coarse mesh


def design() -> dict:
    text = (files("minor.data") / "minor_smr_design.toml").read_text(encoding="utf-8")
    return {key: entry["value"] for key, entry in tomllib.loads(text)["core"].items()}


def regions(radius: float, rod: bool = False):
    """Radial and axial edges in cm: narrow on both sides of the edge of the core and, with
    `rod`, around the control rod and the middle plane."""
    r = [0.0, 150.0, 200.0, radius, radius + 10, radius + 25, radius + REFLECTOR]
    upper = [150.0, 200.0, radius, radius + 10, radius + 25, radius + REFLECTOR]
    z = [-value for value in reversed(upper)] + upper
    if rod:
        r = sorted(r + [ROD_RADIUS, 25.0, 50.0])
        z = sorted(z + [-30.0, 0.0, 30.0])
    return np.array(r), np.array(z)


def power_tally(radius: float):
    import openmc

    mesh = openmc.CylindricalMesh(
        r_grid=np.linspace(0, radius, RINGS + 1), z_grid=np.linspace(-radius, radius, LAYERS + 1)
    )
    tally = openmc.Tally(name="power")
    tally.filters, tally.scores = [openmc.MeshFilter(mesh)], ["kappa-fission"]
    return tally


def mesh_power(result, radius: float):
    """(layers, rings) power density and its standard error, mean 1 over the core."""
    tally = result.get_tally(name="power")
    area = np.diff(np.linspace(0, radius, RINGS + 1) ** 2)
    total, error = (a.ravel().reshape(LAYERS, RINGS) / area for a in (tally.mean, tally.std_dev))
    mean = np.average(total.mean(axis=0), weights=area)
    return total / mean, error / mean
