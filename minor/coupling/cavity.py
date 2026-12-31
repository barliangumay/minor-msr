"""Steady coupled solution of the CNRS molten salt cavity.

Each iteration: one time step of the flow (lid and buoyancy), k and flux from the temperature and
the moving precursors, one time step of the temperature. The steps only lead to the steady state
(pseudo-transient); plain fixed-point iteration does not converge with buoyancy.
"""

from dataclasses import dataclass

import numpy as np

from minor.core.grid import Grid
from minor.data.cnrs import Cnrs
from minor.neutronics.diffusion import solve_eigen
from minor.thermal.cavity_flow import Flow, solve_flow
from minor.thermal.transport_2d import Transport, solve_transport

GRAVITY = 9.81  # m/s^2, down
HEAT_TRANSFER = 1e6  # W/m^3/K, to a sink at the reference temperature


@dataclass(frozen=True)
class Coupled:
    k: float
    fissions: np.ndarray  # 1/m^3/s
    temperature: np.ndarray  # K
    flow: Flow
    delayed_source: np.ndarray  # sum of lambda_i C_i, 1/m^3/s
    flux: np.ndarray  # (G, ny, nx), 1/m^2/s
    precursors: np.ndarray  # (I, ny, nx), 1/m^3
    lid_velocity: float  # m/s
    full: bool  # moving precursors, feedback and buoyancy all on
    iterations: int


def solve_coupled(
    grid: Grid,
    data: Cnrs,
    power: float,
    lid_velocity: float,
    *,
    moving_precursors: bool = True,
    feedback: bool = True,
    buoyancy: bool = True,
    temperature=None,
    dt: float = 2.0,
    tolerance: float = 1e-7,
    max_iterations: int = 500,
    flow_solver=solve_flow,
) -> Coupled:
    """`power` in W for a depth of 1 m. `temperature` (K) is a first guess. `flow_solver` has
    the arguments of `solve_flow`; an external flow code takes its place (adapters)."""
    if not (np.isfinite(power) and power >= 0):
        raise ValueError(f"power must be >= 0 W, got {power}")
    reference = data.reference_temperature
    temperature = np.full(grid.shape, reference) if temperature is None else temperature
    beta = data.beta.sum()
    chi_prompt = (1 - beta) * data.chi_prompt[:, None, None]
    chi_delayed = data.chi_delayed[:, None, None]
    removal = (data.total - np.diag(data.scatter))[:, None, None]
    sink = HEAT_TRANSFER / data.heat_capacity
    flow = flow_solver(grid, data.viscosity, lid_velocity)
    flux, delayed, k = None, None, None
    precursors, guesses = None, [None] * len(data.decay)

    for iteration in range(1, max_iterations + 1):
        if buoyancy:
            lift = GRAVITY * data.expansion * (temperature - reference)
            previous = flow
            flow = flow_solver(
                grid, data.viscosity, lid_velocity,
                force=(np.zeros(grid.shape), lift), initial=flow, dt=dt,
            )
            flow_change = max(np.abs(flow.u - previous.u).max(), np.abs(flow.v - previous.v).max())
        else:
            flow_change = 0.0
        density = 1 - data.expansion * (temperature - reference) if feedback else np.ones(grid.shape)
        if moving_precursors and (precursors is None or buoyancy):
            precursors = [
                Transport(grid, flow.u, flow.v, data.viscosity / data.schmidt, decay)
                for decay in data.decay
            ]

        def emission(production, precursors=precursors):
            """Neutron source of a fission production field, and lambda C for the output."""
            nonlocal delayed
            if precursors is None:
                delayed = beta * production
            else:
                delayed = np.zeros(grid.shape)
                for i, (transport, share) in enumerate(zip(precursors, data.beta, strict=True)):
                    # one limiter correction per call: it converges along with the eigenvalue iteration
                    guesses[i] = transport.solve(share * production, guesses[i], sweeps=1)
                    delayed += data.decay[i] * guesses[i]
            return chi_prompt * production + chi_delayed * delayed

        eigen = solve_eigen(
            grid,
            data.diffusion[:, None, None] / density,
            removal * density,
            data.scatter[:, :, None, None] * density,
            (data.nu * data.fission)[:, None, None] * density,
            data.chi_prompt,  # not used, emission replaces it
            emission=emission,
            flux=flux,
        )
        flux = eigen.flux
        fissions = np.tensordot(data.fission, flux, axes=1) * density
        production = np.tensordot(data.nu * data.fission, flux, axes=1) * density
        emission(production)  # lambda C of the converged flux
        scale = power / (data.energy_per_fission * (fissions * grid.volumes).sum())
        fissions = fissions * scale
        storage = 1 / dt if buoyancy else 0.0  # with a fixed flow the steady solve is direct
        new = solve_transport(
            grid, flow.u, flow.v, data.viscosity / data.prandtl, sink + storage,
            data.energy_per_fission * fissions / data.heat_capacity
            + sink * reference + storage * temperature,
        )
        change = np.abs(new - temperature).max() / reference
        k_change = np.inf if k is None else abs(eigen.k - k) / eigen.k
        temperature, k = new, eigen.k
        if (change <= tolerance and k_change <= tolerance
                and flow_change <= tolerance * GRAVITY * dt):
            if moving_precursors:
                concentrations = np.array(guesses)
            else:
                concentrations = (data.beta / data.decay)[:, None, None] * production
            return Coupled(
                k, fissions, temperature, flow, delayed * scale / k,
                flux * scale, concentrations * scale / k, lid_velocity,
                moving_precursors and feedback and buoyancy, iteration,
            )
    raise RuntimeError(
        f"coupling did not converge after {max_iterations} iterations, "
        f"last temperature change {change * reference:.3g} K"
    )
