"""MSRE in X-Y-Z: the R-Z regions and cross sections laid into a box around the vessel.

A cell crossed by a circle gets the area average of the regions, sampled on a fine sub-grid;
cells mostly outside the vessel are left out, so the round surface becomes a staircase. The rod
thimbles stay smeared as in the cross-section table.
"""

from dataclasses import dataclass

import numpy as np

from minor.neutronics.diffusion_3d import solve_eigen_3d
from minor.neutronics.msre_rz import NAMES, area_fractions, load_msre_xs

SAMPLES = 8  # sub-cells per cell and direction


@dataclass(frozen=True)
class Core3d:
    k: float
    power: np.ndarray  # (nz, ny, nx), mean 1 over the cells of the reactor
    fill: np.ndarray  # (nz, ny, nx)
    widths: tuple  # (dx, dy, dz), m
    origin: tuple  # corner of the box (x, y, z), m
    iterations: int


def solve_msre_3d(xs: dict | None = None, n: int = 40, nz: int = 60) -> Core3d:
    """`n` x `n` x `nz` cells; static fuel at the base temperature of the table."""
    xs = load_msre_xs() if xs is None else xs
    if not (n >= 8 and nz >= 8):
        raise ValueError(f"need at least 8 cells in every direction, got {n} x {n} x {nz}")
    edges_r, edges_z = xs["r_edges"], xs["z_edges"]
    radius = float(edges_r[-1])
    dx, dz = 2 * radius / n, float(edges_z[-1] - edges_z[0]) / nz
    fine = -radius + (np.arange(n * SAMPLES) + 0.5) * dx / SAMPLES
    r = np.hypot(fine[None, :], fine[:, None])
    # (ny, nx, region): share of each cell's area in each radial region
    region = np.searchsorted(edges_r[1:], r)
    share = np.stack(
        [(region == i).reshape(n, SAMPLES, n, SAMPLES).mean(axis=(1, 3))
         for i in range(len(edges_r) - 1)],
        axis=-1,
    )
    inside = share.sum(axis=-1)
    share = share / np.where(inside > 0, inside, 1)[..., None]
    along_z = area_fractions(edges_z[0] + np.arange(nz + 1) * dz, edges_z, False)

    def cells(values):
        return np.einsum("km,jil,...ml->...kji", along_z, share, values, optimize=True)

    fill = np.broadcast_to(inside >= 0.5, (nz, n, n)).copy()
    constants = {}
    for name in NAMES:
        convert = np.reciprocal if name == "diffusion" else np.asarray
        field = cells(convert(xs[f"base_{name}"]))
        field[..., ~fill] = 1.0  # not used; keeps the inversion defined
        constants[name] = convert(field)
    eigen = solve_eigen_3d(
        (dx, dx, dz), fill, constants["diffusion"], constants["removal"], constants["scatter"],
        constants["production"], xs["base_chi"],
    )
    power = (constants["kappa"] * eigen.flux).sum(axis=0) * fill
    power /= power[fill].mean()
    return Core3d(
        eigen.k, power, fill, (dx, dx, dz), (-radius, -radius, float(edges_z[0])),
        eigen.iterations,
    )
