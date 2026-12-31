"""Pump transients of the MSRE at zero power on the R-Z grid.

The flux keeps its shape while a control rod holds the power, so only the precursors move. They
are born where the R-Z diffusion solution has fissions, are carried by the salt through the
vessel and the loop outside it, and count with the adjoint flux at the place where they decay,
weighted with the spectrum of the delayed neutrons:

    loss = beta_eff - sum_i lambda_i <adjoint chi_i, e c_i> / <adjoint chi, production>.

Flow paths, salt fractions and volumes are those of the coupled steady state (coupling/msre.py);
cross sections and delayed neutron data come from OpenMC (ENDF/B-VII.1).
"""

import math

import numpy as np

from minor.coupling.msre import FILM, _Vessel
from minor.data.loop import load_loop
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt
from minor.neutronics.diffusion import solve_eigen
from minor.neutronics.msre_rz import cross_sections, load_msre_xs, mixed, msre_grid, solve_msre
from minor.thermal.channels import split_flow

TEMPERATURE = 922.0  # K, 1200 F: the tests were isothermal
COURANT = 0.5


def _half_slope(c: np.ndarray, axis: int) -> np.ndarray:
    """Half the van Albada slope, what a face adds to the cell upstream of it."""
    first = np.take(c, [0], axis)
    last = np.take(c, [-1], axis)
    back = np.diff(c, axis=axis, prepend=first)
    ahead = np.diff(c, axis=axis, append=last)
    product, squares = back * ahead, back**2 + ahead**2
    slope = product * (back + ahead) / np.where(squares > 0, squares, 1)
    return 0.5 * np.where(product > 0, slope, 0.0)


class PumpModel:
    """State: precursors per salt volume in the vessel (6, nz, nr) and outside it (6, n)."""

    def __init__(self, nr: int = 39, nz: int = 59, outside_cells: int = 60):
        xs = load_msre_xs()
        self.grid = grid = msre_grid(xs, nr, nz)
        c = cross_sections(grid, xs, TEMPERATURE, TEMPERATURE)
        flux = solve_msre(grid, xs, TEMPERATURE, TEMPERATURE).flux
        spectrum = np.broadcast_to(c["chi"][:, None, None], flux.shape)
        adjoint = solve_eigen(
            grid, c["diffusion"], c["removal"], c["scatter"].swapaxes(0, 1), spectrum,
            c["production"], tolerance=1e-8,
        ).flux
        volumes = grid.volumes
        weight = (adjoint * spectrum * (c["production"] * flux).sum(axis=0) * volumes).sum()
        self.source = (mixed(grid, xs, "beta") * c["production"] * flux).sum(axis=1)
        self.importance = volumes / weight * np.array(
            [(adjoint * chi[:, None, None]).sum(axis=0) for chi in xs["base_chi_delayed"]]
        )
        self.decay = np.asarray(xs["decay_constant"], dtype=float)
        self.effective = (self.source * self.importance).sum(axis=(1, 2))

        parts = {part.name: part.volume for part in load_loop("msre").parts}
        vessel = _Vessel(grid, xs["z_edges"], parts)
        self.salt = np.maximum(vessel.salt, FILM)
        data, salt = load_reactor("msre"), load_salt("msre_fuel")
        inlet = data["core_inlet_temperature"].value
        self.flow = data["fuel_mass_flow_rate"].value / float(salt.density(inlet))  # m^3/s
        viscosity = float(salt.viscosity(TEMPERATURE))
        # ponytail: the bypass share of design flow at every flow
        (core, bypass), _ = split_flow(
            self.flow, vessel.channels, float(salt.density(TEMPERATURE)), [viscosity] * 2
        )
        self.velocity = vessel.velocity(core, bypass)
        divergence = np.diff(self.velocity, axis=0) / grid.dy
        self.entering, self.leaving = np.maximum(divergence, 0), np.maximum(-divergence, 0)
        self.up = vessel.up
        out = self.leaving * volumes
        self.from_core = out * self.up / (out * self.up).sum()
        self.from_downcomer = out * ~self.up / (out * ~self.up).sum()
        self.outside_cells = outside_cells
        self.outside_volume = sum(parts.values()) - (self.salt * volumes).sum()
        speed = np.maximum(np.abs(self.velocity[1:]), np.abs(self.velocity[:-1]))
        self.fastest = max(  # cells per second at design flow
            float((speed / self.salt / grid.dy).max()),
            self.flow / self.outside_volume * outside_cells,
        )

    def _change(self, vessel, outside, fraction):
        half, v = _half_slope(vessel, 1), self.velocity[1:-1] * fraction
        face = np.zeros((len(vessel), *self.velocity.shape))
        face[:, 1:-1] = np.where(
            v > 0, v * (vessel + half)[:, :-1], v * (vessel - half)[:, 1:]
        )
        returning = np.where(
            self.up,
            (self.from_downcomer * vessel).sum(axis=(1, 2))[:, None, None],
            (outside + _half_slope(outside, 1))[:, -1][:, None, None],
        )
        moved = fraction * (self.entering * returning - self.leaving * vessel)
        decay = self.decay[:, None]
        d_vessel = (
            -np.diff(face, axis=1) / self.grid.dy + moved + self.source
        ) / self.salt - decay[..., None] * vessel
        arriving = (self.from_core * vessel).sum(axis=(1, 2))[:, None]
        faces = np.concatenate([arriving, outside + _half_slope(outside, 1)], axis=1)
        rate = self.flow * fraction / self.outside_volume * self.outside_cells
        return d_vessel, -rate * np.diff(faces, axis=1) - decay * outside

    def step(self, state, fraction: float, dt: float):
        """`dt` seconds at `fraction` of the design flow, second order in time."""
        if not (0 <= fraction < math.inf and dt > 0):
            raise ValueError(f"need a flow fraction >= 0 and dt > 0, got {fraction}, {dt}")
        steps = math.ceil(dt * max(self.fastest * fraction, self.decay.max()) / COURANT)
        h = dt / max(steps, 1)
        vessel, outside = state
        for _ in range(max(steps, 1)):
            a, b = self._change(vessel, outside, fraction)
            c, d = self._change(vessel + h * a, outside + h * b, fraction)
            vessel, outside = vessel + h / 2 * (a + c), outside + h / 2 * (b + d)
        return vessel, outside

    def steady(self, fraction: float, duration: float = 300.0):
        """The state after `duration` seconds of constant flow, from stationary fuel. The
        slowest precursors live 75 s: what is left of the start after 300 s is under 2 % of it."""
        state = (
            self.source / self.salt / self.decay[:, None, None],
            np.zeros((len(self.decay), self.outside_cells)),
        )
        return self.step(state, fraction, duration) if fraction > 0 else state

    def loss(self, state) -> float:
        """Reactivity the control rod has to supply, against stationary fuel."""
        emitted = self.decay[:, None, None] * self.salt * state[0]
        return float(self.effective.sum() - (emitted * self.importance).sum())


def transient(model: PumpModel, test: dict, dt: float = 0.1, delay: float = 0.0) -> np.ndarray:
    """Loss at the measured times of one test of data/benchmarks/msre_pump.toml. `delay` (s)
    shifts the flow table, to see how much its time axis matters."""
    times, fractions = np.array(test["flow_time"]), np.array(test["flow_fraction"])

    def flow(time):
        return float(np.interp(time - delay, times, fractions))

    state = model.steady(flow(0.0))
    losses = [model.loss(state)]
    steps = round(1 / dt)  # the measurements are 1 s apart
    for second in range(1, len(test["time"])):
        for step in range(steps):
            state = model.step(state, flow(second - 1 + (step + 0.5) * dt), dt)
        losses.append(model.loss(state))
    return np.array(losses)
