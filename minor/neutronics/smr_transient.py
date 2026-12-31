"""R-Z spatial kinetics of MINOR-SMR with a control rod that moves and fuel that flows.

Constants come from two tables of regions, one with the rod out and one with it fully in (step
10c). Cells above the tip take the second, cells below the first, the cut cell both by volume.
Delayed neutron precursors move straight up through the core at one speed and come back to the
bottom after the time of the outside loop. No temperature feedback.

`tip` is the height of the lower end of the rod above the middle plane of the core, m: `radius`
is fully out, `-radius` fully in (height of the core = 2 `radius`).

The flux falls inside the absorber within a fraction of a millimetre, so the end of the rod must
not cut a wide cell: its worth then comes out tens of per cent too large. Where a grid is asked
for, a function `tip -> grid` with thin cells at the tip may be given instead; flux and
precursors are moved to the new cells at every position, keeping their integrals.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.sparse import block_array, diags_array
from scipy.sparse.linalg import LinearOperator, gmres, splu

from minor.core.grid import Grid
from minor.neutronics.diffusion import _operator
from minor.neutronics.msre_rz import _cells, area_fractions

ROUND_OFF = 2e-8  # relative residual below which a time step on thin cells is only noise
# 1/s, the six families of ENDF/B-VII.1 (studies/minor_smr_plant/kinetics.toml, year 0)
DECAY = np.array([0.01334, 0.03274, 0.1208, 0.3028, 0.8497, 2.854])


def blend(grid: Grid, out: dict, full: dict, tip: float, radius: float) -> dict:
    """Constants of every cell, (..., ny, nx), with the lower end of the rod at `tip`."""
    if not -radius <= tip <= radius:
        raise ValueError(f"tip must be within the core, -{radius} to {radius} m, got {tip}")
    z = out["z_edges"][0] + grid.y_edges  # from the middle plane
    above_tip = np.clip((z[1:] - tip) / np.diff(z), 0, 1)
    share = (radius - tip) / (2 * radius)  # inserted; used where the rod cannot reach
    in_core = (z[1:] > -radius) & (z[:-1] < radius)
    weight = np.where(in_core, above_tip, share)[:, None]

    def mix(value):
        a, b = (_cells(grid, table, value(table)) for table in (out, full))
        return (1 - weight) * a + weight * b

    c = {name: mix(lambda t, name=name: t[name])
         for name in ("removal", "production", "kappa", "scatter", "inverse_velocity")}
    c["diffusion"] = 1 / mix(lambda t: 1 / t["diffusion"])  # mix transport cross sections
    delayed = mix(lambda t: t["beta"] * t["production"])
    produced = c["production"]
    c["beta"] = np.divide(delayed, produced, out=np.zeros_like(delayed), where=produced > 0)
    return c


def remap(values, old: Grid, new: Grid) -> np.ndarray:
    """Cell means (..., ny, nx) on `old` as cell means on `new`; both have the same radial cells."""
    if old.nx != new.nx or not np.allclose(old.x_edges, new.x_edges):
        raise ValueError("the radial cells of the two meshes must be the same")
    return area_fractions(new.y_edges, old.y_edges, False) @ values


@dataclass
class _Problem:
    grid: Grid
    out: dict
    full: dict
    radius: float
    flow: tuple | None  # (time in the core, time outside), s
    chi_prompt: np.ndarray | None = None

    def __post_init__(self):
        fuel = _cells(self.grid, self.out, self.out["production"]).sum(axis=0) > 0
        rows, columns = np.flatnonzero(fuel.any(axis=1)), np.flatnonzero(fuel.any(axis=0))
        self.fuel = np.s_[..., rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
        height = np.broadcast_to(np.diff(self.grid.y_edges), (self.grid.ny,))[rows[0]:rows[-1] + 1]
        self.dz = height[:, None]
        area = self.grid.volumes[rows[0], columns[0]:columns[-1] + 1]
        self.area = area / area.sum()
        self.speed = 0.0 if self.flow is None else height.sum() / self.flow[0]
        self.decay = np.asarray(self.out.get("decay", DECAY), dtype=float)

    @property
    def returned(self) -> np.ndarray:
        """Share of each family that survives the outside loop."""
        return np.zeros_like(self.decay) if self.flow is None else np.exp(-self.decay * self.flow[1])

    def precursors(self, source, old, step: float, inlet) -> np.ndarray:
        """One implicit upwind step of length `step` (inf: steady state), bottom to top."""
        inverse = 0.0 if np.isinf(step) else 1 / step
        out = np.empty_like(source)
        below = inlet[:, None]
        for k, dz in enumerate(self.dz[:, 0]):
            carried = self.speed / dz
            out[:, k] = (inverse * old[:, k] + carried * below + source[:, k]) / (
                inverse + carried + self.decay[:, None])
            below = out[:, k]
        return out

    def steady_precursors(self, source) -> np.ndarray:
        """With the inlet fed by the outlet of the same state."""
        nothing = np.zeros_like(source)
        none = self.precursors(source, nothing, np.inf, np.zeros(len(self.decay)))
        one = self.precursors(nothing, nothing, np.inf, np.ones(len(self.decay)))
        back = self.returned
        inlet = back * self.outlet(none) / (1 - back * self.outlet(one))
        return none + one * inlet[:, None, None]

    def outlet(self, precursors) -> np.ndarray:
        return precursors[:, -1] @ self.area

    def matrix(self, c, k: float, inverse_step: float = 0.0, with_fission: bool = True):
        groups = len(c["diffusion"])
        blocks = []
        for g in range(groups):
            row = []
            for h in range(groups):
                coupling = np.zeros(self.grid.shape)
                if h != g:
                    coupling = coupling - c["scatter"][h, g]
                if with_fission:
                    prompt = (1 - c["beta"][:, h].sum(axis=0)) * c["production"][h]
                    coupling = coupling - self.chi_prompt[g] * prompt / k
                diagonal = diags_array(coupling.ravel())
                if h == g:
                    diagonal = diagonal + _operator(
                        self.grid, c["diffusion"][g], c["removal"][g], "vacuum"
                    ) + diags_array(inverse_step * c["inverse_velocity"][g].ravel())
                row.append(diagonal)
            blocks.append(row)
        return block_array(blocks, format="csr")


def _sweep(matrix, groups: int) -> LinearOperator:
    """One pass over the groups, fast first, with a factorisation of each group by itself."""
    size = matrix.shape[0] // groups
    slices = [slice(g * size, (g + 1) * size) for g in range(groups)]
    lower = [matrix[s][:, : s.start] for s in slices]
    factors = [splu(matrix[s][:, s].tocsc()) for s in slices]

    def apply(residual):
        found = np.empty_like(residual)
        for s, below, factor in zip(slices, lower, factors, strict=True):
            found[s] = factor.solve(residual[s] - below @ found[: s.start])
        return found

    return LinearOperator(matrix.shape, apply)


def _solve(matrix, right, guess, preconditioner, floor: float = 0.0):
    """Correct `guess`: solve for what is left of the residual, made of size one.

    On thin cells round-off leaves a plain residual near 1e-8 of `right`, so no tolerance against
    `right` can be asked. GMRES on the swept system, as for the coupled groups of `diffusion`:
    BiCGSTAB broke down here.
    """
    left = preconditioner @ (right - matrix @ guess)
    size = np.linalg.norm(left)
    least = floor * np.linalg.norm(preconditioner @ right) if floor else 0.0
    if size <= least:
        return guess
    swept = LinearOperator(matrix.shape, lambda x: preconditioner @ (matrix @ x), dtype=float)
    found, failed = gmres(swept, left / size, rtol=1e-6, atol=least / size, restart=60, maxiter=50)
    if failed:
        raise RuntimeError(f"the neutron flux did not converge (gmres {failed})")
    return guess + size * found


def _power_iteration(matrix, emission, produced, size, tolerance, max_iterations=3000):
    """(k, vector) of matrix x = emission(x) / k; `produced(x)` measures the source."""
    groups = matrix.shape[0] // size
    preconditioner = _sweep(matrix, groups)
    x, k = np.ones(matrix.shape[0]), 1.0
    for _ in range(max_iterations):
        new = _solve(matrix, emission(x) / k, x, preconditioner)
        found = k * produced(new) / produced(x)
        new *= np.linalg.norm(x) / np.linalg.norm(new)
        done = abs(found - k) < tolerance and np.abs(new - x).max() < 100 * tolerance * new.max()
        x, k = new, found
        if done:
            return k, x
    raise RuntimeError("the eigenvalue did not converge")


@dataclass(frozen=True)
class Start:
    mesh: object  # Grid, or a function tip -> Grid
    problem: _Problem
    tip: float
    k: float
    flux: np.ndarray  # (G, ny, nx)
    precursors: np.ndarray  # (family, core rows, core columns)


def steady(
    grid, out: dict, full: dict, tip: float, radius: float, flow: tuple | None = None,
    tolerance: float = 1e-11,  # the delayed source is 0.6 % of the whole: converge far below
) -> Start:
    """Critical state (fission divided by k) with the rod at `tip`.

    `grid` is a Grid or a function `tip -> Grid`.

    `flow` is (time of the salt in the core, time outside it) in s; None for fuel at rest.
    """
    if flow is not None and not (flow[0] > 0 and flow[1] >= 0):
        raise ValueError(f"need a time in the core > 0 and outside >= 0 s, got {flow}")
    mesh = grid
    grid = mesh(tip) if callable(mesh) else mesh
    problem = _Problem(grid, out, full, radius, flow)
    c = blend(grid, out, full, tip, radius)
    produced = c["production"].sum(axis=0) * grid.volumes
    share = (c["beta"] * c["production"]).sum(axis=(1, 2, 3)) / c["production"].sum()
    chi, chi_delayed = out["chi"], out["chi_delayed"]
    problem.chi_prompt = (chi - share @ chi_delayed) / (1 - share.sum())
    shape = c["production"].shape
    matrix = problem.matrix(c, 1.0, with_fission=False)

    def fields(x):
        flux = x.reshape(shape)
        prompt = ((1 - c["beta"].sum(axis=0)) * c["production"] * flux).sum(axis=0)
        source = (c["beta"] * c["production"] * flux).sum(axis=1)
        inner = source[problem.fuel]
        return prompt, source, problem.steady_precursors(inner)

    def emission(x):
        prompt, _, precursors = fields(x)
        delayed = np.zeros((len(problem.decay), *grid.shape))
        delayed[problem.fuel] = problem.decay[:, None, None] * precursors
        return (problem.chi_prompt[:, None, None] * prompt
                + np.tensordot(chi_delayed.T, delayed, axes=1)).ravel()

    def total(x):
        return (c["production"] * x.reshape(shape) * grid.volumes).sum()

    k, x = _power_iteration(matrix, emission, total, produced.size, tolerance)
    x /= total(x)
    prompt, source, precursors = fields(x)
    return Start(mesh, problem, tip, k, x.reshape(shape), precursors / k)


def march(start: Start, tip, dt: float, steps: int, floor: float = ROUND_OFF) -> np.ndarray:
    """Power after each step of `dt` (s), relative to the start; `tip(t)` in m.

    A step whose residual is below `floor` of the source is not solved; 0 solves every step.
    """
    if not (dt > 0 and steps >= 1):
        raise ValueError(f"need dt > 0 s and steps >= 1, got {dt} and {steps}")
    p, k = start.problem, start.k
    grid, chi_delayed = p.grid, p.out["chi_delayed"]
    decay = p.decay[:, None, None]
    tau = 2 * dt / 3
    flux, precursors = start.flux, start.precursors
    before_flux, before_precursors = flux, precursors

    def power_of(c, flux):
        return (c["kappa"] * flux * grid.volumes).sum()

    first = power_of(blend(grid, p.out, p.full, start.tip, p.radius), flux)
    times, outlets = [0.0], [p.outlet(precursors)]  # for what comes back from the loop
    at, matrix, preconditioner = None, None, None
    power = np.empty(steps)
    for n in range(steps):
        t = (n + 1) * dt
        position = float(tip(t))
        if position != at:
            at = position
            moved = start.mesh(at) if callable(start.mesh) else grid
            if moved is not grid and not np.array_equal(moved.y_edges, grid.y_edges):
                then = p
                p = _Problem(moved, p.out, p.full, p.radius, p.flow, p.chi_prompt)
                flux, before_flux = (remap(v, grid, moved) for v in (flux, before_flux))
                carried = []
                for values in (precursors, before_precursors):
                    everywhere = np.zeros((len(p.decay), *grid.shape))
                    everywhere[then.fuel] = values
                    carried.append(remap(everywhere, grid, moved)[p.fuel])
                precursors, before_precursors = carried
                grid = moved
            c = blend(grid, p.out, p.full, at, p.radius)
            matrix = p.matrix(c, k, inverse_step=1 / tau)
            # factorised anew at every position: cells the absorber has left differ too much
            preconditioner = _sweep(matrix, len(flux))
        old_flux = (4 * flux - before_flux) / 3
        old_precursors = (4 * precursors - before_precursors) / 3
        delayed = np.zeros((len(p.decay), *grid.shape))
        delayed[p.fuel] = decay * (2 * precursors - before_precursors)
        right = (np.tensordot(chi_delayed.T, delayed, axes=1)
                 + c["inverse_velocity"] * old_flux / tau).ravel()
        before_flux, before_precursors = flux, precursors
        flux = _solve(matrix, right, flux.ravel(), preconditioner, floor=floor).reshape(flux.shape)

        source = (c["beta"] * c["production"] * flux).sum(axis=1)[p.fuel] / k
        inlet = np.zeros(len(p.decay))
        if p.flow is not None:
            left = t - p.flow[1]  # when what comes in now left the core
            history = np.array(outlets)
            inlet = p.returned * np.array(
                [np.interp(left, times, history[:, i]) for i in range(len(p.decay))])
        precursors = p.precursors(source, old_precursors, tau, inlet)
        times.append(t)
        outlets.append(p.outlet(precursors))
        power[n] = power_of(c, flux) / first
    return power


def parameters(start: Start) -> tuple[np.ndarray, float]:
    """(delayed fraction of each family, generation time) weighted by the adjoint, fuel at rest."""
    p = start.problem
    c = blend(p.grid, p.out, p.full, start.tip, p.radius)
    shape = c["production"].shape
    matrix = p.matrix(c, 1.0, with_fission=False).T.tocsr()
    prompt_part = (1 - c["beta"].sum(axis=0)) * c["production"]
    delayed_part = c["beta"] * c["production"]  # (family, G, ny, nx)
    chi_delayed = p.out["chi_delayed"]

    def emission(y):
        y = y.reshape(shape)
        weight = prompt_part * np.tensordot(p.chi_prompt, y, axes=1)
        for i, chi in enumerate(chi_delayed):
            weight = weight + delayed_part[i] * np.tensordot(chi, y, axes=1)
        return weight.ravel()

    # the transposed groups couple upwards: the sweep is only a weaker preconditioner there
    _, y = _power_iteration(matrix, emission, lambda v: v.sum(), shape[1] * shape[2], 1e-9)
    y = y.reshape(shape)
    by_family = np.array([(delayed_part[i] * start.flux).sum(axis=0)
                          * np.tensordot(chi, y, axes=1) for i, chi in enumerate(chi_delayed)])
    total = by_family.sum() + (
        (prompt_part * start.flux).sum(axis=0) * np.tensordot(p.chi_prompt, y, axes=1)).sum()
    total /= start.k
    generation = (y * c["inverse_velocity"] * start.flux).sum() / total
    return by_family.sum(axis=(1, 2)) / start.k / total, float(generation)


def point_kinetics(start: Start, worth: float, time: float) -> float:
    """Power `time` s after a step of `worth` (1/k before - 1/k after) from `start` at rest."""
    beta, generation = parameters(start)
    decay = start.problem.decay
    size = len(decay) + 1
    system = np.zeros((size, size))
    system[0, 0] = (worth * start.k - beta.sum()) / generation
    system[0, 1:] = decay
    system[1:, 0] = beta / generation
    system[1:, 1:] = -np.diag(decay)
    state = np.concatenate([[1.0], beta / (generation * decay)])
    return float((expm(system * time) @ state)[0])
