"""Steady incompressible laminar flow in a closed X-Y cavity whose top wall moves.

Staggered grid: u on the vertical cell faces, v on the horizontal ones, pressure in the cells.
Central differences, Picard linearisation, velocities and pressure solved together.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from minor.core.grid import Grid


@dataclass(frozen=True)
class Flow:
    u: np.ndarray  # (ny, nx + 1), m/s
    v: np.ndarray  # (ny + 1, nx), m/s
    p: np.ndarray  # (ny, nx), m^2/s^2, mean zero
    iterations: int


def _momentum(index, along, across, viscosity, step, cross, lid):
    """Convection and diffusion of the velocity component on the faces normal to `step`.

    `index` numbers the inner faces, (rows, n - 1). `along` is that velocity on all faces,
    (rows, n + 1), and `across` the other one, (rows + 1, n). `lid` is the velocity of the wall
    after the last row. The v equations are the u equations of the transposed arrays.
    """
    rows, columns, values = [], [], []
    diagonal = np.zeros(index.shape)
    known = np.zeros(index.shape)  # right-hand side from the walls

    def link(here, there, value):
        rows.append(index[here].ravel())
        columns.append(index[there].ravel())
        values.append(value.ravel())

    everything = slice(None)
    # neighbours along the velocity, faces of the control volume at the cell centres
    flux = (along[:, :-1] + along[:, 1:]) / 2 / step  # (rows, n)
    conductance = viscosity / step**2
    diagonal += 2 * conductance + (flux[:, 1:] - flux[:, :-1]) / 2
    east, west = (everything, slice(None, -1)), (everything, slice(1, None))
    link(east, west, flux[:, 1:-1] / 2 - conductance)
    link(west, east, -flux[:, 1:-1] / 2 - conductance)
    # neighbours across, faces at the cell corners
    flux = (across[:, :-1] + across[:, 1:]) / 2 / cross  # (rows + 1, n - 1), zero on the walls
    conductance = viscosity / cross**2
    north, south = (slice(None, -1), everything), (slice(1, None), everything)
    inner = flux[1:-1]
    diagonal[north] += conductance + inner / 2
    diagonal[south] += conductance - inner / 2
    link(north, south, inner / 2 - conductance)
    link(south, north, -inner / 2 - conductance)
    # walls half a cell away
    diagonal[0] += 2 * conductance
    diagonal[-1] += 2 * conductance
    known[-1] += 2 * conductance * lid
    rows.append(index.ravel())
    columns.append(index.ravel())
    values.append(diagonal.ravel())
    return rows, columns, values, known


def solve_flow(
    grid: Grid,
    viscosity: float,
    lid_velocity: float,
    force=None,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    initial: Flow | None = None,
    dt: float | None = None,
) -> Flow:
    """`viscosity` is kinematic (m^2/s); `force` an acceleration (fx, fy) at the cell centres.

    With `dt` (s), one implicit Euler step from `initial` is taken instead of the steady state.
    """
    if not viscosity > 0:
        raise ValueError(f"viscosity must be > 0 m^2/s, got {viscosity}")
    ny, nx = grid.shape
    if nx < 2 or ny < 2:
        raise ValueError(f"flow needs at least 2 x 2 cells, got {nx} x {ny}")
    if dt is not None and (initial is None or not dt > 0):
        raise ValueError(f"a time step needs dt > 0 and an initial flow, got dt = {dt}")
    fx, fy = (np.zeros(grid.shape),) * 2 if force is None else force
    n_u, n_v = ny * (nx - 1), (ny - 1) * nx
    iu = np.arange(n_u).reshape(ny, nx - 1)
    iv = n_u + np.arange(n_v).reshape(ny - 1, nx)
    ip = n_u + n_v + np.arange(nx * ny).reshape(ny, nx)
    size = n_u + n_v + nx * ny

    # pressure gradient and continuity do not change between iterations
    rows, columns, values = [], [], []
    for faces, low, high, step in (
        (iu, ip[:, :-1], ip[:, 1:], grid.dx),
        (iv, ip[:-1], ip[1:], grid.dy),
    ):
        one = np.full(faces.size, 1 / step)
        for row, column, value in (
            (faces, high, one),
            (faces, low, -one),
            (low, faces, one),  # the face is the outflow of the low cell
            (high, faces, -one),
        ):
            rows.append(row.ravel())
            columns.append(column.ravel())
            values.append(value)
    rows, columns, values = (np.concatenate(x) for x in (rows, columns, values))
    pinned = ip[0, 0]  # its continuity equation follows from all the others
    keep = rows != pinned
    fixed = (
        np.append(rows[keep], pinned),
        np.append(columns[keep], pinned),
        np.append(values[keep], 1.0),
    )

    u, v = np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    if initial is not None:
        u, v = initial.u.copy(), initial.v.copy()
    for iteration in range(1, max_iterations + 1):
        in_u = _momentum(iu, u, v, viscosity, grid.dx, grid.dy, lid_velocity)
        in_v = _momentum(iv.T, v.T, u.T, viscosity, grid.dy, grid.dx, 0.0)
        if dt is not None:  # storage term of the step
            faces = np.concatenate([iu.ravel(), iv.ravel()])
            fixed_now = (
                np.concatenate([fixed[0], faces]),
                np.concatenate([fixed[1], faces]),
                np.concatenate([fixed[2], np.full(faces.size, 1 / dt)]),
            )
        else:
            fixed_now = fixed
        matrix = coo_matrix(
            (
                np.concatenate([fixed_now[2], *in_u[2], *in_v[2]]),
                (
                    np.concatenate([fixed_now[0], *in_u[0], *in_v[0]]),
                    np.concatenate([fixed_now[1], *in_u[1], *in_v[1]]),
                ),
            ),
            shape=(size, size),
        ).tocsc()
        right = np.zeros(size)
        right[iu] = in_u[3] + (fx[:, :-1] + fx[:, 1:]) / 2
        right[iv] = in_v[3].T + (fy[:-1] + fy[1:]) / 2
        if dt is not None:
            right[iu] += u[:, 1:-1] / dt
            right[iv] += v[1:-1] / dt
        solution = spsolve(matrix, right)
        new_u, new_v = u.copy(), v.copy()
        new_u[:, 1:-1], new_v[1:-1] = solution[iu], solution[iv]
        change = max(np.abs(new_u - u).max(), np.abs(new_v - v).max())
        scale = max(np.abs(new_u).max(), np.abs(new_v).max(), abs(lid_velocity))
        u, v, pressure = new_u, new_v, solution[ip]
        if dt is not None or change <= tolerance * scale + 1e-12:  # m/s, for a fluid that stays at rest
            return Flow(u, v, pressure - pressure.mean(), iteration)
    raise RuntimeError(
        f"flow did not converge after {max_iterations} iterations, last change {change:.3g} m/s"
    )
