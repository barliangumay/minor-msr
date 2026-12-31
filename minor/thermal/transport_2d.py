"""Steady transport of a scalar on an X-Y or R-Z grid:

div(u c) - div(diffusivity grad c) + sink c = source, no diffusive flux through the walls.

Convection is upwind with the van Albada limiter of the loop model, second order where the
solution is smooth. The limited part is put on the right-hand side and iterated.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from minor.core.grid import Grid


def _half_slope(c: np.ndarray) -> np.ndarray:
    """Half the van Albada slope along the last axis; zero in the cells next to a wall."""
    back = np.diff(c, axis=-1, prepend=c[..., :1])
    ahead = np.diff(c, axis=-1, append=c[..., -1:])
    product, squares = back * ahead, back**2 + ahead**2
    slope = product * (back + ahead) / np.where(squares > 0, squares, 1)
    return 0.5 * np.where(product > 0, slope, 0.0)


def _correction(c, flux, step, below=1.0, above=1.0) -> np.ndarray:
    """What the limited slopes add to the right-hand side, for the faces normal to the last axis."""
    half = _half_slope(c)
    face = np.where(flux > 0, half[..., :-1], -half[..., 1:])  # face value minus upwind value
    carried = flux / step * face
    right = np.zeros_like(c)
    right[..., :-1] -= carried * np.broadcast_to(above, c.shape)[..., :-1]
    right[..., 1:] += carried * np.broadcast_to(below, c.shape)[..., 1:]
    return right


class Transport:
    """`solve` for one flow, diffusivity and sink, factorised once for many sources.

    `u`, `v` are face velocities (m/s), zero on the walls; `sink` in 1/s, `source` in c/s.
    """

    def __init__(
        self, grid: Grid, u, v, diffusivity: float, sink,
        tolerance: float = 1e-9, max_iterations: int = 500,
    ):
        ny, nx = grid.shape
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        for name, array, shape in (("u", u, (ny, nx + 1)), ("v", v, (ny + 1, nx))):
            if array.shape != shape:
                raise ValueError(f"{name}: shape {array.shape}, expected {shape}")
        if not diffusivity > 0:
            raise ValueError(f"diffusivity must be > 0 m^2/s, got {diffusivity}")
        sink = np.broadcast_to(np.asarray(sink, dtype=float), grid.shape)
        if sink.min() < 0 or not sink.any():
            raise ValueError("sink must be >= 0 and not zero everywhere, or the level of c is free")
        index = np.arange(nx * ny).reshape(grid.shape)
        diagonal = sink.copy()
        rows, columns, values = [], [], []
        below, above = (np.broadcast_to(w, grid.shape) for w in grid.x_weights)
        ones = np.ones(grid.shape)
        for flux, low, high, step, out, into in (
            (u[:, 1:-1], (slice(None), slice(None, -1)), (slice(None), slice(1, None)), grid.dx,
             above, below),
            (v[1:-1], (slice(None, -1),), (slice(1, None),), grid.dy, ones, ones),
        ):
            flow, conductance = flux / step, diffusivity / step**2
            forward, back = np.maximum(flow, 0), np.minimum(flow, 0)
            diagonal[low] += (forward + conductance) * out[low]  # leaves the low cell
            diagonal[high] += (-back + conductance) * into[high]
            rows += [index[low], index[high]]
            columns += [index[high], index[low]]
            values += [(back - conductance) * out[low], (-forward - conductance) * into[high]]
        rows.append(index)
        columns.append(index)
        values.append(diagonal)
        rows, columns, values = (
            np.concatenate([a.ravel() for a in x]) for x in (rows, columns, values)
        )
        matrix = coo_matrix((values, (rows, columns)), shape=(nx * ny, nx * ny)).tocsc()
        self.grid, self.u, self.v, self.sink = grid, u, v, sink
        self.tolerance, self.max_iterations = tolerance, max_iterations
        self.solver = splu(matrix)

    def solve(self, source, guess=None, sweeps: int | None = None) -> np.ndarray:
        """With `sweeps`, only that many limiter corrections of `guess` are made, unchecked.

        For a caller that repeats the call with its last result until its own iteration converges.
        """
        grid = self.grid
        right = np.broadcast_to(np.asarray(source, dtype=float), grid.shape)
        c = guess
        if c is None:
            c = self.solver.solve(right.ravel()).reshape(grid.shape)  # first-order upwind
        for _ in range(self.max_iterations if sweeps is None else sweeps):
            corrected = (
                _correction(c, self.u[:, 1:-1], grid.dx, *grid.x_weights)
                + _correction(c.T, self.v[1:-1].T, grid.dy).T
            )
            new = self.solver.solve((right + corrected).ravel()).reshape(grid.shape)
            change = np.abs(new - c).max()
            c = new
            if change <= self.tolerance * np.abs(c).max():
                # the limited faces cancel in the sum, so the sink must take all of the source
                volumes = grid.volumes
                removed, given = (self.sink * c * volumes).sum(), (right * volumes).sum()
                if not abs(removed - given) <= 1e-6 * np.abs(right * volumes).sum():
                    raise ValueError(
                        f"no balance: sink removes {removed:.6g} of a source of {given:.6g}; "
                        "the sink is too small to fix the level of c"
                    )
                return c
        if sweeps is not None:
            return c
        raise RuntimeError(
            f"transport did not converge after {self.max_iterations} iterations, "
            f"last change {change:.3g}"
        )


def solve_transport(grid: Grid, u, v, diffusivity: float, sink, source, **settings) -> np.ndarray:
    """One solution of the transport equation; see `Transport`."""
    return Transport(grid, u, v, diffusivity, sink, **settings).solve(source)
