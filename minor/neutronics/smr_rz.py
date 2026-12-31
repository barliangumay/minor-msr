"""MINOR-SMR at L2: diffusion or SP3 on an R-Z grid with group constants of regions from OpenMC.

The table (minor/data/minor_smr_xs.npz, written by validation/smr_neutronics/generate_xs.py) holds
the constants at one temperature, for a bare core inside its graphite reflector, fuel at rest.
"""

from importlib.resources import files

import numpy as np

from minor.core.grid import GradedGrid, refine
from minor.neutronics.diffusion import solve_eigen
from minor.neutronics.msre_rz import Core, area_fractions, mixed, msre_grid, power_density

grid_of = msre_grid  # over the whole table, y from its lower edge


def load_table(name: str = "minor_smr_xs") -> dict:
    with np.load(files("minor.data") / f"{name}.npz") as table:
        return {key: table[key][()] for key in table.files}


def graded_grid(table, nr, nz, radial_surfaces=(), axial_surfaces=(), finest=0.01) -> GradedGrid:
    """`grid_of` with cells of width `finest` (m) at the surfaces of a strong absorber.

    Surfaces are radii and, for `axial_surfaces`, heights from the middle plane of the core, m.
    """
    even = grid_of(table, nr, nz)
    middle = -table["z_edges"][0]
    return GradedGrid(
        refine(even.x_edges, radial_surfaces, finest),
        refine(even.y_edges, [middle + z for z in axial_surfaces], finest),
        radial=True,
    )


def solve(table: dict, nr: int = 0, nz: int = 0, sp3: bool = False, grid=None) -> Core:
    """On an even grid of `nr` x `nz` cells, or on `grid`."""
    grid = grid or grid_of(table, nr, nz)
    base = {f"base_{name}": table[name] for name in ("removal", "production", "kappa", "scatter")}
    # mix transport cross sections, not diffusion coefficients
    base |= {"base_transport": 1 / table["diffusion"]} | {e: table[e] for e in ("r_edges", "z_edges")}
    c = {name: mixed(grid, base, name)
         for name in ("transport", "removal", "production", "kappa", "scatter")}
    eigen = solve_eigen(
        grid, 1 / c["transport"], c["removal"], c["scatter"], c["production"], table["chi"],
        tolerance=1e-7, sp3=sp3,
    )
    return Core(eigen.k, eigen.flux, power_density(grid, c, eigen.flux))


def power_on_mesh(table, power, radius, half_height, rings=10, layers=10, grid=None) -> np.ndarray:
    """(layers, rings): mean power of equal parts of the core, mean 1 over the core.

    `radius` and `half_height` in m; the core lies in the middle of the table.
    """
    nz, nr = power.shape
    grid = grid or grid_of(table, nr, nz)
    z = table["z_edges"][0] + grid.y_edges
    r = grid.x_edges
    ring_edges = np.linspace(0, radius, rings + 1)
    layer_edges = np.linspace(-half_height, half_height, layers + 1)
    along_r = area_fractions(ring_edges, r, True)  # (mesh cell, grid cell)
    along_z = area_fractions(layer_edges, z, False)
    # a cell across the edge of the core has all its power in the part inside: the reflector
    # gives none. Its mean, over the whole cell, is scaled up to that part.
    inside = np.outer(area_fractions(z, np.array([-half_height, half_height]), False)[:, 0],
                      area_fractions(r, np.array([0.0, radius]), True)[:, 0])
    within = np.divide(power, inside, out=np.zeros_like(power), where=inside > 0)
    mesh = along_z @ within @ along_r.T
    return mesh / np.average(mesh.mean(axis=0), weights=np.diff(ring_edges**2))
