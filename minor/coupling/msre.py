"""Steady MSRE on an R-Z grid: diffusion, circulating precursors, channel flow and temperature.

The salt goes down the downcomer, through the lower head, up through the graphite channels and
the gap between graphite and core can (a bypass), and leaves through the upper head. Flow is
axial in every grid column; in the heads it enters or leaves a column gradually, which stands
for the radial flow there. The salt volumes of the heads and of the whole circuit are those of
the loop data (loops/msre.toml); what the model does not hold in the vessel is outside it.

Precursor concentration c is per volume of salt, with salt fraction e and superficial
velocity U:  div(U c) - div(D grad c) + lambda e c = beta P / k.
"""

from dataclasses import dataclass

import numpy as np

from minor.adapters.openmc_msre import load_spec
from minor.core.grid import Grid
from minor.data.loop import load_loop
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt
from minor.neutronics.diffusion import solve_eigen
from minor.neutronics.msre_rz import area_fractions, cross_sections, load_msre_xs, msre_grid
from minor.thermal.channels import Channel, split_flow
from minor.thermal.transport_2d import Transport

DIFFUSIVITY = 1e-6  # m^2/s, of precursors; axial flow dominates it
FILM = 0.02  # salt fraction given to cells without salt, to keep them solvable
# data that `factors` may scale, for uncertainty studies
FACTORS = ("density", "heat_capacity", "viscosity", "conductance", "flow", "production",
           "absorption", "delayed_fraction")


@dataclass(frozen=True)
class Msre:
    grid: Grid
    k: float
    flux: np.ndarray  # (G, ny, nx), total fission neutron production 1 s^-1 before scaling
    power: np.ndarray  # W/m^3
    salt_temperature: np.ndarray  # K
    graphite_temperature: np.ndarray  # K, the salt temperature where there is no graphite
    delayed_source: np.ndarray  # sum of lambda_i e c_i, per fission neutron born per second
    core_flow: float  # m^3/s through the graphite channels
    bypass_flow: float  # m^3/s through the gap at the core can
    total_flow: float  # m^3/s
    outlet_temperature: float  # K
    salt_fraction: np.ndarray  # salt volume per cell volume
    outside_time: float  # s the salt spends outside the vessel
    iterations: int


class _Vessel:
    """Where the salt is and goes, on one grid. Lengths in metres."""

    def __init__(self, grid: Grid, z_edges: np.ndarray, volumes: dict):
        spec = load_spec()
        cm = 0.01
        self.graphite_radius = spec["graphite_radius"] * cm
        self.can_inner = spec["core_can_inner_radius"] * cm
        can_outer = spec["core_can_outer_radius"] * cm
        vessel = spec["vessel_inner_radius"] * cm
        self.top = spec["graphite_top"] * cm
        bottom_inner, top_inner = z_edges[1], z_edges[-2]
        pitch, width = spec["stringer_width"] * cm, spec["channel_width"] * cm
        straight = spec["channel_length"] * cm - width
        area = width * straight + np.pi * width**2 / 4
        self.fraction = 2 * area / pitch**2  # two channels per stringer
        core_area = np.pi * self.graphite_radius**2
        gap = self.can_inner - self.graphite_radius
        self.channels = [
            Channel(2 * core_area / pitch**2, area, 4 * area / (2 * straight + np.pi * width),
                    self.top),
            Channel(1, np.pi * (self.can_inner**2 - self.graphite_radius**2), 2 * gap, self.top),
        ]

        radii = np.array([0, self.graphite_radius, self.can_inner, can_outer, vessel,
                          spec["vessel_outer_radius"] * cm])
        heights = np.array([z_edges[0], bottom_inner, 0.0, self.top, top_inner, z_edges[-1]])
        along_r = area_fractions(np.arange(grid.nx + 1) * grid.dx, radii, True)
        faces = z_edges[0] + np.arange(grid.ny + 1) * grid.dy
        along_z = area_fractions(faces, heights, False)
        # salt fraction per (axial, radial) region
        regions = np.zeros((5, 5))
        regions[2] = [self.fraction, 1, 0, 1, 0]
        # heads: the salt volume of the loop data, spread evenly; above the core only, since
        # the salt over the downcomer does not flow
        regions[1, :4] = volumes["lower_plenum"] / (np.pi * vessel**2 * -bottom_inner)
        regions[3, :2] = volumes["upper_plenum"] / (
            np.pi * self.can_inner**2 * (top_inner - self.top)
        )
        self.salt = along_z @ regions @ along_r.T

        rings = np.pi * grid.dx**2 * (2 * np.arange(grid.nx) + 1)
        in_core, in_gap, outside = rings * along_r[:, 0], rings * along_r[:, 1], rings * along_r[:, 3]
        self.up = (in_core > 0) | (in_gap > outside)
        down = ~self.up & (outside > 0)
        in_gap = np.where(self.up, in_gap, 0)  # a downcomer column carries no upward flow
        if not (down.any() and in_gap.sum() > 0):
            raise ValueError(
                f"nr = {grid.nx} is too coarse to separate the gap from the downcomer"
            )
        self.core_share = in_core / in_core.sum()
        self.gap_share = in_gap / in_gap.sum()
        self.down_share = np.where(down, outside, 0) / outside[down].sum()
        self.rings = rings

        self.z = faces[:-1] + grid.dy / 2
        self.in_core = (self.z > 0) & (self.z < self.top)
        lower = np.clip((faces - bottom_inner) / (0 - bottom_inner), 0, 1)
        upper = np.clip((top_inner - faces) / (top_inner - self.top), 0, 1)
        self.ramp_up = np.minimum(lower, upper)
        self.ramp_down = np.where(faces <= self.top, lower, 0.0)

    def velocity(self, core_flow: float, bypass_flow: float) -> np.ndarray:
        """Superficial velocity on the z faces, (ny + 1, nx)."""
        upward = core_flow * self.core_share + bypass_flow * self.gap_share
        downward = (core_flow + bypass_flow) * self.down_share
        v = (np.outer(self.ramp_up, upward) - np.outer(self.ramp_down, downward)) / self.rings
        v[0] = v[-1] = 0
        return v


class _Precursors:
    """Delayed source of a production field; the return through the loop is iterated."""

    def __init__(self, grid, vessel, v, data, outside_time, fractions):
        self.vessel = vessel
        self.decay = np.array(data["decay_constants"].value)
        self.fractions = fractions
        salt = np.maximum(vessel.salt, FILM)
        divergence = (v[1:] - v[:-1]) / grid.dy
        self.entering, leaving = np.maximum(divergence, 0), np.maximum(-divergence, 0)
        u = np.zeros((grid.ny, grid.nx + 1))
        self.solvers = [
            Transport(grid, u, v, DIFFUSIVITY, rate * salt + leaving) for rate in self.decay
        ]
        self.salt = salt
        flow = leaving * grid.volumes
        self.from_core = flow * vessel.up / (flow * vessel.up).sum()
        self.from_downcomer = flow * ~vessel.up / (flow * ~vessel.up).sum()
        self.after_loop = np.exp(-self.decay * outside_time)
        self.c = [np.zeros(grid.shape) for _ in self.decay]

    def __call__(self, production):
        """sum lambda e c for the fission neutron field `production`."""
        total = 0.0
        for i, solver in enumerate(self.solvers):
            c = self.c[i]
            returning = np.where(
                self.vessel.up,
                (self.from_downcomer * c).sum(),
                (self.from_core * c).sum() * self.after_loop[i],
            )
            source = self.fractions[i] * production + self.entering * returning
            self.c[i] = solver.solve(source, guess=c if c.any() else None, sweeps=1)
            total = total + self.decay[i] * self.salt * self.c[i]
        return total


def solve_msre_coupled(
    nr: int = 78, nz: int = 118, power: float = 1e7, *, moving_precursors: bool = True,
    flow_fraction: float = 1.0, outside_time: float | None = None, tolerance: float = 1e-3,
    max_iterations: int = 30, factors: dict | None = None,
) -> Msre:
    """Steady state at `power` (W) with the design inlet temperature. Effective delayed
    fractions of ORNL-TM-730; `tolerance` in K. `outside_time` (s) replaces the value that
    follows from the loop volumes and the flow. `factors` scales the data named in FACTORS."""
    if not (np.isfinite(power) and power >= 0):
        raise ValueError(f"power must be >= 0 W, got {power}")
    factors = factors or {}
    for name, value in factors.items():
        if name not in FACTORS or not (np.isfinite(value) and value > 0):
            raise ValueError(f"unknown or non-positive factor {name} = {value}")
    scale = dict.fromkeys(FACTORS, 1.0) | factors
    data, salt = load_reactor("msre"), load_salt("msre_fuel")
    xs = load_msre_xs()
    grid = msre_grid(xs, nr, nz)
    volumes = {part.name: part.volume for part in load_loop("msre").parts}
    vessel = _Vessel(grid, xs["z_edges"], volumes)
    inlet = data["core_inlet_temperature"].value
    density = float(salt.density(inlet)) * scale["density"]
    capacity = float(salt.heat_capacity(inlet)) * scale["heat_capacity"]
    if not 0 < flow_fraction <= 1:
        raise ValueError(f"flow fraction must be in (0, 1], got {flow_fraction}")
    full_flow = data["fuel_mass_flow_rate"].value * scale["flow"] / density
    total_flow = flow_fraction * full_flow
    if outside_time is None:
        modelled = (vessel.salt * grid.volumes).sum()
        outside_time = (sum(volumes.values()) - modelled) / total_flow
    if not (np.isfinite(outside_time) and outside_time >= 0):
        raise ValueError(f"time outside the vessel must be >= 0 s, got {outside_time}")
    fractions = np.array(data["delayed_fractions"].value) * scale["delayed_fraction"]
    beta = fractions.sum()

    core_volume = np.pi * vessel.graphite_radius**2 * vessel.top
    exchange = data["graphite_fuel_conductance"].value * scale["conductance"] / core_volume
    graphite_share = data["graphite_heat_fraction"].value
    graphite_here = vessel.in_core[:, None] & (vessel.core_share > 0)

    fuel = np.full(grid.shape, inlet)
    graphite = fuel.copy()
    flux = None
    precursors = None
    for iteration in range(1, max_iterations + 1):
        constants = cross_sections(grid, xs, fuel, graphite)
        constants["production"] = constants["production"] * scale["production"]
        # only absorption: scaling the whole removal would lose the neutrons that scatter down
        out = constants["scatter"].sum(axis=1) - np.einsum("gg...->g...", constants["scatter"])
        constants["removal"] = out + (constants["removal"] - out) * scale["absorption"]
        viscosity = salt.viscosity(fuel[vessel.in_core][:, vessel.up].mean()) * scale["viscosity"]
        (core_flow, bypass_flow), _ = split_flow(
            total_flow, vessel.channels, density, [viscosity, viscosity]
        )
        if moving_precursors:
            v = vessel.velocity(core_flow, bypass_flow)
            old = None if precursors is None else precursors.c
            precursors = _Precursors(grid, vessel, v, data, outside_time, fractions)
            if old is not None:
                precursors.c = old
        delayed = [None]

        def emission(
            production, chi=constants["chi"], delayed=delayed, precursors=precursors
        ):
            if not moving_precursors:
                return chi[:, None, None] * production
            delayed[0] = precursors(production)  # the eigenvalue iteration divides all by k
            return chi[:, None, None] * ((1 - beta) * production + delayed[0])

        eigen = solve_eigen(
            grid, constants["diffusion"], constants["removal"], constants["scatter"],
            constants["production"], constants["chi"], tolerance=1e-10, emission=emission,
            flux=flux,
        )
        k, flux = eigen.k, eigen.flux
        density_of_power = (constants["kappa"] * flux).sum(axis=0)
        density_of_power *= power / (density_of_power * grid.volumes).sum()

        heat = density_of_power * grid.volumes  # W per cell
        upward = core_flow * vessel.core_share + bypass_flow * vessel.gap_share
        along = np.where(vessel.in_core[:, None] & vessel.up, heat, 0.0)
        rest = power - along.sum()  # heads and downcomer: warms the salt before the core
        warm = inlet + rest / (density * capacity * total_flow)
        rise = (np.cumsum(along, axis=0) - along / 2) / (density * capacity * upward.clip(1e-12))
        new_fuel = np.where(vessel.up, warm + rise, inlet)
        new_graphite = new_fuel + np.where(
            graphite_here, graphite_share * density_of_power / exchange, 0.0
        )
        change = max(np.abs(new_fuel - fuel).max(), np.abs(new_graphite - graphite).max())
        fuel, graphite = new_fuel, new_graphite
        if change <= tolerance:
            column_heat = along.sum(axis=0).sum()
            outlet = warm + column_heat / (density * capacity * total_flow)
            if moving_precursors:
                source = delayed[0] / k
            else:
                source = beta * (constants["production"] * flux).sum(axis=0) / k
            return Msre(
                grid, k, flux, density_of_power, fuel, graphite, source, float(core_flow),
                float(bypass_flow), float(total_flow), float(outlet), vessel.salt,
                float(outside_time), iteration,
            )
    raise RuntimeError(f"MSRE coupling did not converge, last change {change:.3g} K")
