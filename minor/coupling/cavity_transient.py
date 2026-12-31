"""Time-dependent solution of the CNRS molten salt cavity, second-order backward differences.

Fission sources are divided by the k of the steady state, so that state is exactly critical.
One step: temperature gives the cross sections, all neutron groups are solved together with the
delayed source of the old precursors, then precursors, flow and temperature are advanced.

BDF2 is one implicit Euler step of length 2 dt / 3 from (4 x_n - x_{n-1}) / 3, which lets the
solvers of the steady phases do the work.

The velocity that carries precursors and heat is one level behind or linearised between levels,
a first-order part: on 16 x 16 cells at 0.1 Hz it moves the phase by about 0.04 degrees at 200
steps per period. The gain is second order.
"""

import numpy as np
from scipy.sparse import block_array, diags_array
from scipy.sparse.linalg import LinearOperator, bicgstab, splu

from minor.core.grid import Grid
from minor.coupling.cavity import GRAVITY, HEAT_TRANSFER, Coupled
from minor.data.cnrs import Cnrs
from minor.neutronics.diffusion import _operator
from minor.thermal.cavity_flow import Flow, solve_flow
from minor.thermal.transport_2d import Transport, solve_transport


def march(grid: Grid, data: Cnrs, start: Coupled, gamma, dt: float, steps: int) -> np.ndarray:
    """Power (W) after each step of `dt` (s) from `start`; `gamma(t)` is in W/m^3/K."""
    if not (dt > 0 and steps >= 1):
        raise ValueError(f"need dt > 0 s and steps >= 1, got {dt} and {steps}")
    if not start.full:
        raise ValueError("the start must be fully coupled: moving precursors, feedback, buoyancy")
    reference = data.reference_temperature
    lid_velocity = start.lid_velocity
    beta = data.beta.sum()
    groups = len(data.diffusion)
    removal = data.total - np.diag(data.scatter)
    scatter = data.scatter - np.diag(np.diag(data.scatter))
    chi_prompt = (1 - beta) * data.chi_prompt / start.k
    chi_delayed = data.chi_delayed
    production = data.nu * data.fission
    decay = data.decay[:, None, None]

    temperature, flux, precursors = start.temperature, start.flux, start.precursors
    flow: Flow = start.flow
    # the level before: the start is steady, so it is the start itself
    before = temperature, flux, precursors, flow
    tau = 2 * dt / 3
    preconditioner = None
    power = np.empty(steps)

    for step in range(steps):
        old_temperature, old_flux, old_precursors = (
            (4 * now - earlier) / 3
            for now, earlier in zip((temperature, flux, precursors), before[:3], strict=True)
        )
        old_flow = Flow(*((4 * getattr(flow, a) - getattr(before[3], a)) / 3 for a in "uvp"), 0)
        # temperature and precursors the neutrons see, extrapolated to the new time level;
        # the values of the last level would make the power lag by one step
        guess_temperature = 2 * temperature - before[0]
        guess_precursors = 2 * precursors - before[2]
        before = temperature, flux, precursors, flow
        density = 1 - data.expansion * (guess_temperature - reference)
        flat = density.ravel()
        blocks = []
        for g in range(groups):
            row = []
            for h in range(groups):
                coupling = -(scatter[h, g] + chi_prompt[g] * production[h]) * flat
                if h == g:
                    leakage = _operator(grid, data.diffusion[g] / density, removal[g] * density,
                                        "vacuum")
                    row.append(leakage + diags_array(coupling + data.inverse_velocity[g] / tau))
                else:
                    row.append(diags_array(coupling))
            blocks.append(row)
        matrix = block_array(blocks, format="csc")
        right = (
            chi_delayed[:, None, None] * (decay * guess_precursors).sum(axis=0)
            + data.inverse_velocity[:, None, None] * old_flux / tau
        ).ravel()
        if preconditioner is None:  # the matrix changes little: factorise it once
            factor = splu(matrix)
            preconditioner = LinearOperator(matrix.shape, factor.solve)
        solution, failed = bicgstab(
            matrix, right, x0=flux.ravel(), M=preconditioner, rtol=1e-11, atol=0.0
        )
        if failed:
            raise RuntimeError(f"neutron flux did not converge at step {step + 1}")
        flux = solution.reshape(flux.shape)

        produced = np.tensordot(production, flux, axes=1) * density
        precursors = np.array([
            Transport(grid, flow.u, flow.v, data.viscosity / data.schmidt, rate + 1 / tau).solve(
                share * produced / start.k + old / tau, guess=old, sweeps=2
            )
            for rate, share, old in zip(data.decay, data.beta, old_precursors, strict=True)
        ])
        flow = solve_flow(
            grid, data.viscosity, lid_velocity,
            force=(np.zeros(grid.shape), GRAVITY * data.expansion * (guess_temperature - reference)),
            initial=old_flow, dt=tau,
        )
        fissions = np.tensordot(data.fission, flux, axes=1) * density
        sink = gamma((step + 1) * dt) / data.heat_capacity
        temperature = solve_transport(
            grid, flow.u, flow.v, data.viscosity / data.prandtl, sink + 1 / tau,
            data.energy_per_fission * fissions / data.heat_capacity
            + sink * reference + old_temperature / tau,
        )
        power[step] = data.energy_per_fission * (fissions * grid.volumes).sum()
    return power


def frequency_response(
    grid: Grid, data: Cnrs, start: Coupled, frequency: float, steps_per_period: int = 50,
    periods: int | None = None, amplitude: float = 0.1, marcher=None,
) -> tuple[float, float]:
    """(gain, phase in degrees) of the power for a sine on the heat transfer coefficient.

    Taken from the last period; by default enough periods are run to pass 30 s before it. Gain is
    (Pmax - Pavg) / Pavg over the relative amplitude of the coefficient, as in Tiberga et al.
    (2020). Phase is that of the first harmonic.
    """
    if not start.fissions.any():
        raise ValueError("no power at the start: there is no response to measure")
    if periods is None:
        periods = int(np.ceil(30 * frequency)) + 1  # the start-up dies out in some 10 s
    dt = 1 / (frequency * steps_per_period)
    omega = 2 * np.pi * frequency

    def gamma(t):
        return HEAT_TRANSFER * (1 + amplitude * np.sin(omega * t))

    run = march if marcher is None else marcher  # `march_3d` has the same arguments
    power = run(grid, data, start, gamma, dt, periods * steps_per_period)[-steps_per_period:]
    t = (np.arange(1, periods * steps_per_period + 1) * dt)[-steps_per_period:]
    basis = np.stack([np.ones_like(t), np.sin(omega * t), np.cos(omega * t)], axis=1)
    _, sine, cosine = np.linalg.lstsq(basis, power, rcond=None)[0]
    phase = np.degrees(np.arctan2(cosine, sine))
    gain = (power.max() - power.mean()) / power.mean() / amplitude
    return float(gain), float(phase)
