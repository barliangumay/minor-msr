"""MSRE diffusion on an R-Z grid with homogenised cross sections from OpenMC.

The table (minor/data/msre_xs.npz, written by validation/msre_diffusion/generate_xs.py) holds
8-group constants per region at a base temperature, at a hotter fuel and at a hotter graphite.
They are taken as linear in the two temperatures. A cell that straddles regions gets their
volume average.
"""

from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from minor.core.grid import Grid
from minor.neutronics.diffusion import solve_eigen

NAMES = ("diffusion", "removal", "production", "kappa", "scatter")
BEYOND = 0.2  # of the table step, how far outside the two temperatures is accepted


def load_msre_xs(name: str = "msre_xs_detailed") -> dict:
    """The table of the detailed OpenMC model; `msre_xs` is that of the simplified one."""
    with np.load(files("minor.data") / f"{name}.npz") as table:
        return {name: table[name][()] for name in table.files}


def area_fractions(cells: np.ndarray, regions: np.ndarray, radial: bool) -> np.ndarray:
    """(cell, region): share of each cell that lies in each region, along one axis."""
    low = np.maximum(cells[:-1, None], regions[None, :-1])
    high = np.maximum(np.minimum(cells[1:, None], regions[None, 1:]), low)
    size = (lambda a, b: b**2 - a**2) if radial else (lambda a, b: b - a)
    return size(low, high) / size(cells[:-1], cells[1:])[:, None]


def msre_grid(xs: dict, nr: int, nz: int) -> Grid:
    """R-Z grid over the whole vessel; y is measured from the bottom of the vessel."""
    z = xs["z_edges"]
    return Grid(nr, nz, float(xs["r_edges"][-1]), float(z[-1] - z[0]), radial=True)


def _cells(grid: Grid, xs: dict, values):
    """Volume average of a region table (..., nz, nr) over the cells of `grid`."""
    z = xs["z_edges"]
    along_r = area_fractions(grid.x_edges, xs["r_edges"], True)
    along_z = area_fractions(z[0] + grid.y_edges, z, False)
    return np.einsum("jk,il,...kl->...ji", along_z, along_r, values, optimize=True)


def mixed(grid: Grid, xs: dict, name: str) -> np.ndarray:
    """A constant of the base temperature on the cells of `grid`."""
    return _cells(grid, xs, xs[f"base_{name}"])


def cross_sections(grid: Grid, xs: dict, fuel_temperature=None, graphite_temperature=None) -> dict:
    """Constants of every cell, (..., ny, nx), for temperatures given as numbers or cell fields."""
    base, step = float(xs["temperature"]), float(xs["step"])
    changes = {}
    for case, value in (("fuel", fuel_temperature), ("graphite", graphite_temperature)):
        value = np.asarray(base if value is None else value, dtype=float)
        low, high = base - BEYOND * step, base + (1 + BEYOND) * step
        if not (np.isfinite(value).all() and value.min() >= low and value.max() <= high):
            raise ValueError(
                f"{case} temperature {value.min():.1f} to {value.max():.1f} K is outside the "
                f"table, {low:.0f} to {high:.0f} K"
            )
        changes[case] = np.broadcast_to((value - base) / step, grid.shape)
    def cells(values):
        return _cells(grid, xs, values)

    result = {}
    for name in NAMES:
        # mix transport cross sections, not diffusion coefficients
        convert = np.reciprocal if name == "diffusion" else np.asarray
        at_base = cells(convert(xs[f"base_{name}"]))
        field = at_base.copy()
        for case, change in changes.items():
            field += (cells(convert(xs[f"{case}_{name}"])) - at_base) * change
        result[name] = convert(field)
    result["chi"] = xs["base_chi"]
    return result


@dataclass(frozen=True)
class Core:
    k: float
    flux: np.ndarray  # (G, ny, nx), total fission neutron production 1 s^-1
    power: np.ndarray  # (ny, nx), power density, mean 1 over the reactor volume


def power_density(grid: Grid, constants: dict, flux: np.ndarray) -> np.ndarray:
    power = (constants["kappa"] * flux).sum(axis=0)
    return power / np.average(power, weights=grid.volumes)


def solve_msre(grid: Grid, xs: dict, fuel_temperature=None, graphite_temperature=None) -> Core:
    """Static fuel, as in the OpenMC model."""
    c = cross_sections(grid, xs, fuel_temperature, graphite_temperature)
    eigen = solve_eigen(
        grid, c["diffusion"], c["removal"], c["scatter"], c["production"], c["chi"],
        tolerance=1e-7,
    )
    return Core(eigen.k, eigen.flux, power_density(grid, c, eigen.flux))
