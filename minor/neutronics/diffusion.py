"""Multigroup neutron diffusion on an X-Y or R-Z grid, as an eigenvalue problem.

-div(D_g grad phi_g) + removal_g phi_g = sum_{h != g} scatter_{h->g} phi_h
    + chi_g / k * sum_h production_h phi_h

With `sp3` the simplified P3 equations are solved instead (Brantley and Larsen 2000), for scattering
made isotropic by the transport correction, so that Sigma_t = 1/(3D). Per group, with
u = phi_0 + 2 phi_2, S the source and Sigma_r the removal:

    -div(D grad u) + Sigma_r u - 2 Sigma_r phi_2 = S
    -div(27 D / 7 grad phi_2) + (5 Sigma_t + 4 Sigma_r) phi_2 - 2 Sigma_r u = -2 S
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import block_array, coo_matrix, diags_array
from scipy.sparse.linalg import LinearOperator, gmres, splu

from minor.core.grid import Grid

BOUNDARIES = ("vacuum", "zero", "reflective")
# Marshak: outward currents of u and of 5 phi_2 = MARSHAK @ (u, phi_2) on a free surface
MARSHAK = np.array([[1 / 2, -3 / 8], [-3 / 8, 21 / 8]])


@dataclass(frozen=True)
class Eigen:
    k: float
    flux: np.ndarray  # (G, ny, nx), total production 1 s^-1
    iterations: int


def _operator(grid: Grid, d: np.ndarray, removal: np.ndarray, boundary: str):
    """Leakage and removal per unit volume of one group."""
    index = np.arange(d.size).reshape(grid.shape)
    diagonal = removal.copy()
    rows, columns, values = [], [], []
    low_weight, high_weight = (np.broadcast_to(w, grid.shape) for w in grid.x_weights)
    ones = np.ones(grid.shape)
    for axis, step in zip((1, 0), grid.steps, strict=True):
        # area of the faces below and above each cell, per cell volume, relative to X-Y
        below, above = (low_weight, high_weight) if axis == 1 else (ones, ones)
        low = [slice(None)] * 2
        high = [slice(None)] * 2
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(low), tuple(high)
        # current per unit flux difference between the two cell middles
        face = 2 * d[a] * d[b] / (step[a] * d[b] + step[b] * d[a])
        low_side, high_side = face * above[a] / step[a], face * below[b] / step[b]
        diagonal[a] += low_side
        diagonal[b] += high_side
        rows += [index[a], index[b]]
        columns += [index[b], index[a]]
        values += [-low_side, -high_side]
        for end, area in ((0, below), (-1, above)):
            wall = tuple(end if k == axis else slice(None) for k in range(2))
            if boundary == "zero":
                diagonal[wall] += 2 * d[wall] / step[wall] ** 2 * area[wall]
            elif boundary == "vacuum":  # Marshak: outward current = flux / 2
                diagonal[wall] += area[wall] / (2 + step[wall] / (2 * d[wall])) / step[wall]
    rows, columns, values = (np.concatenate([a.ravel() for a in x]) for x in (rows, columns, values))
    n = d.size
    return coo_matrix(
        (
            np.concatenate([values, diagonal.ravel()]),
            (np.concatenate([rows, index.ravel()]), np.concatenate([columns, index.ravel()])),
        ),
        shape=(n, n),
    ).tocsc()


def _walls(grid: Grid):
    """The cells on each side of the grid, the area of their face per volume and their width."""
    index = np.arange(grid.shape[0] * grid.shape[1]).reshape(grid.shape)
    low_weight, high_weight = (np.broadcast_to(w, grid.shape) for w in grid.x_weights)
    ones = np.ones(grid.shape)
    hx, hy = grid.steps
    return [(index[:, 0], low_weight[:, 0], hx[:, 0]), (index[:, -1], high_weight[:, -1], hx[:, -1]),
            (index[0], ones[0], hy[0]), (index[-1], ones[-1], hy[-1])]


def _sp3_operator(grid: Grid, d: np.ndarray, removal: np.ndarray, boundary: str):
    """The two equations of one group as one matrix, unknowns u then phi_2."""
    n = d.size
    couple = diags_array(-2 * removal.ravel())
    matrix = block_array(
        [[_operator(grid, d, removal, "reflective"), couple],
         [couple, _operator(grid, 27 * d / 7, 5 / (3 * d) + 4 * removal, "reflective")]], format="coo")
    if boundary == "reflective":
        return matrix.tocsc()
    rows, columns, values = [matrix.row], [matrix.col], [matrix.data]
    for cells, area, step in _walls(grid):
        # cell middle to face
        half = 2 * d.ravel()[cells, None, None] * np.diag([1, 27 / 7]) / step[:, None, None]
        through = half if boundary == "zero" else MARSHAK @ np.linalg.solve(half + MARSHAK, half)
        for i in range(2):
            for j in range(2):
                rows.append(cells + i * n)
                columns.append(cells + j * n)
                values.append(through[:, i, j] * area / step)
    rows, columns, values = (np.concatenate(x) for x in (rows, columns, values))
    return coo_matrix((values, (rows, columns)), shape=(2 * n, 2 * n)).tocsc()


class _Together:
    """The groups that scatter into one another, as one system with the memory of one group.

    One LU of the coupled matrix fills far more than the LU of each group: GMRES solves the
    coupled system, with a sweep over the groups as preconditioner.
    """

    def __init__(self, operators, solvers, scatter, first, scalar, source_of):
        self.operators, self.solvers = operators[first:], solvers[first:]
        self.scatter = scatter[first:, first:]
        self.scalar, self.source_of = scalar, source_of
        self.count = len(self.operators)
        self.guess = None

    def _from(self, fields, g, others):  # what group g receives from `others`
        return sum(self.scatter[h, g] * fields[h] for h in others if h != g)

    def _product(self, x):
        parts = np.split(x, self.count)
        fields = [self.scalar(part) for part in parts]
        return np.concatenate([
            self.operators[g] @ parts[g]
            - self.source_of(self._from(fields, g, range(self.count)))
            for g in range(self.count)
        ])

    def _sweep(self, residual):
        fields, parts = [], []
        for g, part in enumerate(np.split(residual, self.count)):
            if g:
                part = part + self.source_of(self._from(fields, g, range(g)))
            parts.append(self.solvers[g].solve(part))
            fields.append(self.scalar(parts[g]))
        return np.concatenate(parts)

    def solve(self, sources):
        """Scalar flux of each group for the source that comes from outside these groups."""
        right = np.concatenate([self.source_of(source) for source in sources])
        # The sweep is applied on the left, so convergence is judged on what it returns: on a
        # graded mesh the plain residual stays above 1e-12 from round-off alone.
        swept = LinearOperator((right.size, right.size), lambda x: self._sweep(self._product(x)), dtype=float)
        found, info = gmres(
            swept, self._sweep(right), x0=self.guess, rtol=1e-12, atol=0.0, restart=60, maxiter=50
        )
        if info != 0:
            raise RuntimeError(f"the coupled groups did not converge (gmres info {info})")
        self.guess = found
        return [self.scalar(part) for part in np.split(found, self.count)]


def solve_eigen(
    grid: Grid,
    diffusion,
    removal,
    scatter,
    production,
    chi,
    boundary: str = "vacuum",
    tolerance: float = 1e-8,
    max_iterations: int = 5000,
    emission=None,
    flux=None,
    sp3: bool = False,
) -> Eigen:
    """`scatter` is from group to group; `removal` excludes in-group scattering.

    `emission(production_field) -> (G, ny, nx)` is the neutron source of a fission production
    field, `chi * field` if not given; moving precursors change it. `flux` is a first guess.
    With `sp3` the flux returned is the scalar flux phi_0.
    """
    if boundary not in BOUNDARIES:
        raise ValueError(f"unknown boundary {boundary!r}, expected one of {list(BOUNDARIES)}")
    groups = len(diffusion)

    def spread(values, lead, name):
        array = np.asarray(values, dtype=float)
        if array.shape == lead:
            array = array[..., None, None]
        try:
            return np.broadcast_to(array, lead + grid.shape)
        except ValueError:
            raise ValueError(f"{name}: shape {array.shape} does not fit {lead + grid.shape}") from None

    d = spread(diffusion, (groups,), "diffusion")
    removal = spread(removal, (groups,), "removal")
    scatter = spread(scatter, (groups, groups), "scatter")
    production = spread(production, (groups,), "production")
    chi = spread(chi, (groups,), "chi")
    for name, array in (("diffusion", d), ("removal", removal)):
        if not (array > 0).all():
            raise ValueError(f"{name} must be > 0, got {array.min():g}")

    build = _sp3_operator if sp3 else _operator
    operators = [build(grid, d[g], removal[g], boundary) for g in range(groups)]
    # a source enters the second equation -2 times, and the scalar flux is u - 2 phi_2
    weights = np.array([1.0, -2.0]) if sp3 else np.ones(1)

    def source_of(field):
        return np.concatenate([w * field.ravel() for w in weights])

    def scalar(x):
        return sum(w * part for w, part in zip(weights, np.split(x, weights.size), strict=True)).reshape(grid.shape)

    # From `first` on, groups receive from slower ones and are solved together: sweeping them
    # in turn once per fission source can barely converge. The faster ones are swept, which is exact.
    first = min(
        (g for g in range(groups) for h in range(g + 1, groups) if scatter[h, g].any()),
        default=groups,
    )
    solvers = [splu(operator) for operator in operators]
    together = None if first == groups else _Together(operators, solvers, scatter, first, scalar, source_of)
    volumes = grid.volumes
    flux = np.ones((groups, *grid.shape)) if flux is None else np.array(flux, dtype=float)
    flux /= (production * flux * volumes).sum()
    k = 1.0
    for iteration in range(1, max_iterations + 1):
        fission = (production * flux).sum(axis=0)
        born = chi * fission if emission is None else emission(fission)
        new = np.empty_like(flux)

        def down(g, above, born=born, new=new):  # source with the scattering from groups above
            return born[g] + sum(scatter[h, g] * new[h] for h in range(above))

        for g in range(first):
            new[g] = scalar(solvers[g].solve(source_of(down(g, g))))
        if together is not None:
            new[first:] = together.solve([down(g, first) for g in range(first, groups)])
        total = (production * new * volumes).sum()  # the old one is 1
        if not total > 0:
            raise ValueError("no fission production: k is zero")
        change = abs(total - k) / total
        shape_change = np.abs(new / total - flux).max() / np.abs(flux).max()
        k, flux = total, new / total
        if change <= tolerance and shape_change <= 10 * tolerance:
            return Eigen(float(k), flux, iteration)
    raise RuntimeError(
        f"diffusion did not converge after {max_iterations} iterations, last change {change:.3g}"
    )
