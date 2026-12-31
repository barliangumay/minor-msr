"""Multigroup diffusion on a uniform X-Y-Z grid, as an eigenvalue problem.

Arrays are indexed [k, j, i], that is [z, y, x]. `fill` marks the cells that are part of the
reactor; a face towards a cell outside it, or towards the edge of the box, is a boundary. Each
group is solved by conjugate gradients; with upscatter the groups are repeated until they agree.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags_array
from scipy.sparse.linalg import cg

from minor.neutronics.diffusion import BOUNDARIES


@dataclass(frozen=True)
class Eigen3d:
    k: float
    flux: np.ndarray  # (G, nz, ny, nx), total production 1 s^-1; zero outside `fill`
    iterations: int


def _operator(widths, fill, index, d, removal, boundary):
    diagonal = removal.copy()
    rows, columns, values = [], [], []
    sides = (boundary,) * 3 if isinstance(boundary, str) else boundary  # of x, y, z
    for axis, step, side_kind in zip((2, 1, 0), widths, sides, strict=True):
        low = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
        high = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
        both = fill[low] & fill[high]
        i, j = index[low][both], index[high][both]
        di, dj = d[i], d[j]
        face = 2 * di * dj / (di + dj) / step**2
        np.add.at(diagonal, i, face)
        np.add.at(diagonal, j, face)
        rows += [i, j]
        columns += [j, i]
        values += [-face, -face]
        # boundary faces: cells whose neighbour on one side is not part of the reactor
        pad = [(1, 1) if a == axis else (0, 0) for a in range(3)]
        padded = np.pad(fill, pad)
        for side in (slice(None, -2), slice(2, None)):
            neighbour = padded[tuple(side if a == axis else slice(None) for a in range(3))]
            wall = index[fill & ~neighbour]
            if side_kind == "zero":
                np.add.at(diagonal, wall, 2 * d[wall] / step**2)
            elif side_kind == "vacuum":  # Marshak, as in 2D
                np.add.at(diagonal, wall, 1 / (2 + step / (2 * d[wall])) / step)
    n = len(diagonal)
    matrix = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(n, n)
    )
    return (matrix + diags_array(diagonal)).tocsr()


def solve_eigen_3d(
    widths, fill, diffusion, removal, scatter, production, chi, boundary: str = "vacuum",
    tolerance: float = 1e-7, max_iterations: int = 2000,
) -> Eigen3d:
    """`widths` are (dx, dy, dz) in m. Constants are numbers per group or fields (G, nz, ny, nx).

    `boundary` is one name for all faces, or one each for x, y and z.
    """
    sides = (boundary,) * 3 if isinstance(boundary, str) else tuple(boundary)
    if len(sides) != 3 or any(side not in BOUNDARIES for side in sides):
        raise ValueError(f"unknown boundary {boundary!r}, expected one of {list(BOUNDARIES)}")
    if not all(np.isfinite(w) and w > 0 for w in widths):
        raise ValueError(f"every cell width must be > 0 m, got {widths}")
    fill = np.asarray(fill, dtype=bool)
    if fill.ndim != 3 or not fill.any():
        raise ValueError("fill must be a 3D array with at least one cell of the reactor")
    groups = len(diffusion)
    cells = int(fill.sum())
    index = np.full(fill.shape, -1)
    index[fill] = np.arange(cells)

    def spread(values, lead, name):
        array = np.asarray(values, dtype=float)
        if array.shape == lead:
            return np.broadcast_to(array[..., None], (*lead, cells))
        if array.shape == lead + fill.shape:
            return array[..., fill]
        raise ValueError(f"{name}: shape {array.shape} does not fit {lead} or {lead + fill.shape}")

    d = spread(diffusion, (groups,), "diffusion")
    removal = spread(removal, (groups,), "removal")
    scatter = spread(scatter, (groups, groups), "scatter")
    production = spread(production, (groups,), "production")
    chi = spread(chi, (groups,), "chi")
    for name, array in (("diffusion", d), ("removal", removal)):
        if not (array > 0).all():
            raise ValueError(f"{name} must be > 0, got {array.min():g}")

    operators = [_operator(widths, fill, index, d[g], removal[g], boundary) for g in range(groups)]
    jacobi = [diags_array(1 / a.diagonal()) for a in operators]
    upscatter = any(scatter[h, g].any() for g in range(groups) for h in range(g + 1, groups))
    volume = float(np.prod(widths))
    flux = np.ones((groups, cells))
    flux /= (production * flux).sum() * volume
    k = 1.0
    for iteration in range(1, max_iterations + 1):
        born = chi * (production * flux).sum(axis=0)
        new = flux * k  # the level the new flux will have, as a first guess
        # with upscatter a few sweeps per step are enough: the outer iteration finishes the rest
        for _ in range(4 if upscatter else 1):
            for g in range(groups):
                source = born[g] + sum(scatter[h, g] * new[h] for h in range(groups) if h != g)
                new[g], failed = cg(
                    operators[g], source, x0=new[g], M=jacobi[g], rtol=1e-9, atol=0.0
                )
                if failed:
                    raise RuntimeError(f"group {g + 1} did not converge")
        total = float((production * new).sum() * volume)
        if not total > 0:
            raise ValueError("no fission production: k is zero")
        change = abs(total - k) / total
        shape_change = np.abs(new / total - flux).max() / np.abs(flux).max()
        k, flux = total, new / total
        if change <= tolerance and shape_change <= 10 * tolerance:
            full = np.zeros((groups, *fill.shape))
            full[:, fill] = flux
            return Eigen3d(k, full, iteration)
    raise RuntimeError(f"3D diffusion did not converge, last change {change:.3g}")
