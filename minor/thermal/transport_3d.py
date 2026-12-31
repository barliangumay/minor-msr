"""`transport_2d` in X-Y-Z: div(u c) - div(diffusivity grad c) + sink c = source.

Uniform cells, arrays indexed [k, j, i] (z, y, x), no diffusive flux through the walls.
Convection is upwind with the same van Albada correction as in 2D.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from minor.thermal.transport_2d import _correction


class Transport3d:
    """`solve` for one flow, diffusivity and sink, factorised once for many sources.

    `widths` are (dx, dy, dz) in m. `u`, `v`, `w` are face velocities (m/s) along x, y and z,
    zero on the walls, each one longer than the cells along its own direction.
    """

    def __init__(
        self, widths, u, v, w, diffusivity: float, sink,
        tolerance: float = 1e-9, max_iterations: int = 500,
    ):
        u, v, w = (np.asarray(a, dtype=float) for a in (u, v, w))
        nz, ny, nx = u.shape[0], u.shape[1], u.shape[2] - 1
        self.shape = (nz, ny, nx)
        for name, array, shape in (("v", v, (nz, ny + 1, nx)), ("w", w, (nz + 1, ny, nx))):
            if array.shape != shape:
                raise ValueError(f"{name}: shape {array.shape}, expected {shape}")
        if not diffusivity > 0:
            raise ValueError(f"diffusivity must be > 0 m^2/s, got {diffusivity}")
        sink = np.broadcast_to(np.asarray(sink, dtype=float), self.shape)
        if sink.min() < 0 or not sink.any():
            raise ValueError("sink must be >= 0 and not zero everywhere, or the level of c is free")
        index = np.arange(nx * ny * nz).reshape(self.shape)
        diagonal = sink.copy()
        rows, columns, values = [index], [index], [diagonal]
        self.faces = []  # (array axis, velocity on the inner faces, width)
        for axis, velocity, step in zip((2, 1, 0), (u, v, w), widths, strict=True):
            inner = tuple(slice(1, -1) if a == axis else slice(None) for a in range(3))
            low = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
            high = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
            flow, conductance = velocity[inner] / step, diffusivity / step**2
            forward, back = np.maximum(flow, 0), np.minimum(flow, 0)
            diagonal[low] += forward + conductance  # leaves the low cell
            diagonal[high] += -back + conductance
            rows += [index[low], index[high]]
            columns += [index[high], index[low]]
            values += [back - conductance, -forward - conductance]
            self.faces.append((axis, velocity[inner], step))
        rows, columns, values = (
            np.concatenate([a.ravel() for a in x]) for x in (rows, columns, values)
        )
        cells = nx * ny * nz
        self.sink, self.tolerance, self.max_iterations = sink, tolerance, max_iterations
        self.solver = splu(coo_matrix((values, (rows, columns)), shape=(cells, cells)).tocsc())

    def _limited(self, c):  # what the limited slopes add to the right-hand side
        total = np.zeros_like(c)
        for axis, velocity, step in self.faces:
            part = _correction(np.moveaxis(c, axis, -1), np.moveaxis(velocity, axis, -1), step)
            total += np.moveaxis(part, -1, axis)
        return total

    def solve(self, source, guess=None, sweeps: int | None = None) -> np.ndarray:
        """As `Transport.solve`."""
        right = np.broadcast_to(np.asarray(source, dtype=float), self.shape)
        c = guess
        if c is None:
            c = self.solver.solve(right.ravel()).reshape(self.shape)
        for _ in range(self.max_iterations if sweeps is None else sweeps):
            new = self.solver.solve((right + self._limited(c)).ravel()).reshape(self.shape)
            change = np.abs(new - c).max()
            c = new
            if change <= self.tolerance * np.abs(c).max():
                removed, given = (self.sink * c).sum(), right.sum()  # cells of one size
                if not abs(removed - given) <= 1e-6 * np.abs(right).sum():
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


def solve_transport_3d(widths, u, v, w, diffusivity: float, sink, source, **settings) -> np.ndarray:
    """One solution of the transport equation; see `Transport3d`."""
    return Transport3d(widths, u, v, w, diffusivity, sink, **settings).solve(source)
