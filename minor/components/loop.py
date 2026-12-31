"""The loop in the salt volume coordinate: equal cells, carried along by the flow.

The salt is incompressible, so one flow rate is the same number of cells per second
everywhere.
"""

import math

import numpy as np

from minor.core.fields import Mesh
from minor.data.loop import Loop

MIN_CELLS = 100


def loop_mesh(loop: Loop, cells: int = 200) -> tuple[Mesh, dict[str, slice]]:
    """Mesh of about `cells` equal volumes and the cells of each part, in flow order."""
    if not (isinstance(cells, int) and cells >= MIN_CELLS):
        # fewer cells cannot give each part close to its volume
        raise ValueError(f"cells must be a whole number >= {MIN_CELLS}, got {cells!r}")
    total = sum(part.volume for part in loop.parts)
    parts, start = {}, 0
    for part in loop.parts:
        count = max(round(part.volume / total * cells), 1)
        parts[part.name] = slice(start, start + count)
        start += count
    return Mesh("loop", np.full(start, total / start)), parts


def graphite_mesh(mesh: Mesh, parts: dict[str, slice]) -> Mesh:
    """The graphite cells, one beside each salt cell of the core.

    The volumes are those of the salt cells beside them, not of graphite: use the mesh for
    positions and equal weights, not for volume integrals of graphite.
    """
    return Mesh("graphite", mesh.volumes[parts["core"]])


def _limited(values: np.ndarray) -> np.ndarray:
    """Half the van Albada slope of each cell: what the downstream face adds to the cell."""
    back = values - np.roll(values, 1, axis=-1)
    ahead = np.roll(values, -1, axis=-1) - values
    product, squares = back * ahead, back**2 + ahead**2
    slope = product * (back + ahead) / np.where(squares > 0, squares, 1)
    return 0.5 * np.where(product > 0, slope, 0.0)


def transport(values: np.ndarray, rate: float) -> np.ndarray:
    """d(values)/dt for a flow of `rate` cells per second round the periodic loop."""
    face = values + _limited(values)
    return -rate * (face - np.roll(face, 1, axis=-1))


def march(values, rate, duration, source=0.0, decay=0.0) -> np.ndarray:
    """d/dt = transport + source - decay * values over `duration`, second order in time.

    Conservative and bounded. Substeps keep the Courant number at or below one half.
    A root of the right-hand side stays unchanged, whatever the time step.
    """
    if not 0 <= rate < math.inf:
        raise ValueError(f"flow rate must be >= 0 cells/s, got {rate}")
    if not 0 <= duration < math.inf:
        raise ValueError(f"duration must be >= 0 s, got {duration}")
    values = np.array(values, dtype=np.float64)
    fastest = max(rate / 0.5, float(np.max(decay)) / 0.5)
    steps = max(math.ceil(duration * fastest), 1)
    h = duration / steps

    def change(x):
        return transport(x, rate) + source - decay * x

    for _ in range(steps):
        first = values + h * change(values)
        values = 0.5 * (values + first + h * change(first))
    return values


def steady(source: np.ndarray, decay: np.ndarray, rate: float) -> np.ndarray:
    """The values that `march` leaves unchanged. `decay` must be > 0 somewhere."""
    if not 0 <= rate < math.inf:
        raise ValueError(f"flow rate must be >= 0 cells/s, got {rate}")
    cells = source.shape[-1]
    if rate == 0:
        return source / decay
    # solve the first order part directly and iterate on the second order correction
    upwind = rate * (np.eye(cells) - np.roll(np.eye(cells), 1, axis=0)) + np.diag(decay)
    inverse = np.linalg.inv(upwind)
    values = inverse @ source
    for _ in range(500):
        face = _limited(values)
        new = inverse @ (source - rate * (face - np.roll(face, 1)))
        if np.max(np.abs(new - values)) <= 1e-13 * np.max(np.abs(new)):
            return new
        values = new
    raise RuntimeError("steady transport did not converge after 500 iterations")
