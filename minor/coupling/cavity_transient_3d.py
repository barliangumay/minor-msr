"""The transient of `cavity_transient` in X-Y-Z, on the cavity extruded along z.

Flux, precursors and temperature are solved in 3D, with mirror boundaries on the two z faces.
The flow is the 2D one, of the temperature averaged over z, repeated in every layer: there is no
3D flow solver, and for the extruded cavity none is needed. The scheme in time is that of the 2D
march. Neutron groups are solved together by BiCGSTAB with one sweep over the groups as
preconditioner, so only matrices of single groups are factorised.
"""

import numpy as np
from scipy.sparse import diags_array
from scipy.sparse.linalg import LinearOperator, bicgstab, splu

from minor.core.grid import Grid
from minor.coupling.cavity import GRAVITY, Coupled
from minor.data.cnrs import Cnrs
from minor.neutronics.diffusion_3d import _operator
from minor.thermal.cavity_flow import Flow, solve_flow
from minor.thermal.transport_3d import Transport3d

BOUNDARY = ("vacuum", "vacuum", "reflective")  # x, y, z


def march_3d(
    grid: Grid, data: Cnrs, start: Coupled, gamma, dt: float, steps: int,
    layers: int = 4, depth: float = 1.0,
) -> np.ndarray:
    """Power after each step for 1 m of depth, as `march`; `start` is a 2D state on `grid`."""
    if not (dt > 0 and steps >= 1):
        raise ValueError(f"need dt > 0 s and steps >= 1, got {dt} and {steps}")
    if not (layers >= 1 and depth > 0):
        raise ValueError(f"need layers >= 1 and depth > 0 m, got {layers} and {depth}")
    if not start.full:
        raise ValueError("the start must be fully coupled: moving precursors, feedback, buoyancy")
    reference = data.reference_temperature
    beta = data.beta.sum()
    groups = len(data.diffusion)
    removal = data.total - np.diag(data.scatter)
    scatter = data.scatter - np.diag(np.diag(data.scatter))
    chi_prompt = (1 - beta) * data.chi_prompt / start.k
    production = data.nu * data.fission

    shape = (layers, grid.ny, grid.nx)
    cells = layers * grid.ny * grid.nx
    widths = (grid.dx, grid.dy, depth / layers)
    volume = float(np.prod(widths))
    fill = np.ones(shape, bool)
    index = np.arange(cells).reshape(shape)
    w = np.zeros((layers + 1, grid.ny, grid.nx))

    def extrude(field):
        return np.repeat(field[..., None, :, :], layers, axis=-3)

    temperature, flux = extrude(start.temperature), extrude(start.flux).reshape(groups, cells)
    precursors = extrude(start.precursors)
    flow: Flow = start.flow
    before = temperature, flux, precursors, flow
    tau = 2 * dt / 3
    factors = None
    power = np.empty(steps)

    for step in range(steps):
        old_temperature, old_flux, old_precursors = (
            (4 * now - earlier) / 3
            for now, earlier in zip((temperature, flux, precursors), before[:3], strict=True)
        )
        old_flow = Flow(*((4 * getattr(flow, a) - getattr(before[3], a)) / 3 for a in "uvp"), 0)
        guess_temperature = 2 * temperature - before[0]
        guess_precursors = 2 * precursors - before[2]
        before = temperature, flux, precursors, flow
        density = (1 - data.expansion * (guess_temperature - reference)).ravel()
        operators = [
            _operator(widths, fill, index, data.diffusion[g] / density, removal[g] * density,
                      BOUNDARY)
            + diags_array(data.inverse_velocity[g] / tau
                          - chi_prompt[g] * production[g] * density)
            for g in range(groups)
        ]
        # what group g receives from the other groups, per unit of their flux
        gain = [[(scatter[h, g] + chi_prompt[g] * production[h]) for h in range(groups)]
                for g in range(groups)]

        def received(parts, g, others, density=density, gain=gain):
            return density * sum(gain[g][h] * parts[h] for h in others if h != g)

        def product(x, operators=operators, received=received):
            parts = np.split(x, groups)
            return np.concatenate(
                [operators[g] @ parts[g] - received(parts, g, range(groups)) for g in range(groups)]
            )

        if factors is None:  # the matrices change little: factorise them once
            factors = [splu(operator.tocsc()) for operator in operators]

        def sweep(residual, received=received, factors=factors):
            parts = []
            for g, part in enumerate(np.split(residual, groups)):
                if g:
                    part = part + received(parts, g, range(g))
                parts.append(factors[g].solve(part))
            return np.concatenate(parts)

        delayed = (data.decay[:, None, None, None] * guess_precursors).sum(axis=0).ravel()
        right = (data.chi_delayed[:, None] * delayed
                 + data.inverse_velocity[:, None] * old_flux / tau).ravel()
        square = (groups * cells, groups * cells)
        solution, failed = bicgstab(
            LinearOperator(square, product, dtype=float), right, x0=flux.ravel(),
            M=LinearOperator(square, sweep, dtype=float), rtol=1e-11, atol=0.0,
        )
        if failed:
            raise RuntimeError(f"neutron flux did not converge at step {step + 1}")
        flux = solution.reshape(groups, cells)

        produced = (production @ flux * density).reshape(shape)
        u, v = extrude(flow.u), extrude(flow.v)
        precursors = np.array([
            Transport3d(widths, u, v, w, data.viscosity / data.schmidt, rate + 1 / tau).solve(
                share * produced / start.k + old / tau, guess=old, sweeps=2
            )
            for rate, share, old in zip(data.decay, data.beta, old_precursors, strict=True)
        ])
        lift = GRAVITY * data.expansion * (guess_temperature.mean(axis=0) - reference)
        flow = solve_flow(
            grid, data.viscosity, start.lid_velocity,
            force=(np.zeros(grid.shape), lift), initial=old_flow, dt=tau,
        )
        fissions = (data.fission @ flux * density).reshape(shape)
        sink = gamma((step + 1) * dt) / data.heat_capacity
        temperature = Transport3d(
            widths, extrude(flow.u), extrude(flow.v), w, data.viscosity / data.prandtl,
            sink + 1 / tau,
        ).solve(
            data.energy_per_fission * fissions / data.heat_capacity
            + sink * reference + old_temperature / tau
        )
        power[step] = data.energy_per_fission * fissions.sum() * volume / depth
    return power
