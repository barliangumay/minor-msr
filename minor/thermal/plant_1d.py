"""L1 thermal hydraulics of a plant: fuel loops, graphite, heat exchangers and coolant loops.

The fuel network holds the core. Each exchanger joins one of its pipes to a pipe of the coolant
network through the tube wall, in counterflow. Sinks take heat out of a pipe towards a fixed
temperature: the power cycle, seen from the coolant, or the coolant itself where it is not modelled.
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np

from minor.components.network import Network
from minor.core.fields import Field, Mesh
from minor.data.salt import SaltRangeWarning
from minor.design.exchanger import LEAKAGE_HEAT, Exchanger
from minor.thermal.heat_transfer import bank_colburn, tube_nusselt, wall_resistance

MAX_SUBSTEP = 0.5  # s
_nusselt, _colburn = np.vectorize(tube_nusselt), np.vectorize(bank_colburn)
WALL_HEAT_CAPACITY = 4.74e6  # J/(m^3 K), Hastelloy N at 870 K between the values of ORNL-4541, table S.1 (p. xv)


@dataclass(frozen=True)
class Joint:
    """An exchanger of the plant. Both pipes run in counterflow."""

    fuel: str
    coolant: str
    exchanger: Exchanger
    fouling: float = 0.0  # m^2 K/W on the outer area, put on the inside of the tubes
    fuel_in_tubes: bool = True  # as in MINOR-SMR; in the MSRE the fuel is in the shell


@dataclass(frozen=True)
class Sink:
    pipe: str
    conductance: float  # W/K over the whole pipe
    temperature: float  # K


@dataclass(frozen=True)
class Core:
    """The core pipe with its graphite, and where heat is made."""

    pipe: str
    graphite_fraction: float  # of the fission heat
    conductance: float  # graphite to salt, W/K
    graphite_capacity: float  # J/K
    fission: dict[str, float]  # share of all fissions by pipe, adds to 1
    extrapolation: float  # m at each end, of the sine along the core

    def flux(self, network: Network) -> np.ndarray:
        """Shape along the core cells, adds to 1."""
        pipe = next(p for p in network.pipes if p.name == self.pipe)
        z = (np.arange(pipe.cells) + 0.5) * pipe.length / pipe.cells
        shape = np.sin(np.pi * (z + self.extrapolation) / (pipe.length + 2 * self.extrapolation))
        return shape / shape.sum()

    def births(self, network: Network) -> np.ndarray:
        """Share of all fissions in each cell of the network."""
        if abs(sum(self.fission.values()) - 1) > 1e-6:
            raise ValueError(f"the fission shares must add to 1, got {self.fission}")
        out = np.zeros(network.size)
        for name, share in self.fission.items():
            cells = network.cells[name]
            count = cells.stop - cells.start
            out[cells] = share * (self.flux(network) if name == self.pipe else 1 / count)
        return out


def _inside(hx: Exchanger, salt, t, flow) -> np.ndarray:
    """Heat transfer coefficient in the tubes, W/(m^2 K) on their inner area."""
    mu, cp, k = salt.viscosity(t), salt.heat_capacity(t), salt.conductivity(t)
    speed = flow / (hx.tubes * math.pi / 4 * hx.inner**2)
    return _nusselt(np.maximum(speed * hx.inner / mu, 1.0), mu * cp / k) * k / hx.inner


def _outside(hx: Exchanger, salt, t, flow) -> np.ndarray:
    """Heat transfer coefficient across the bank of tubes, W/(m^2 K)."""
    mu, cp, k = salt.viscosity(t), salt.heat_capacity(t), salt.conductivity(t)
    # below a Reynolds number of 1 only conduction is left; the floor stands for it
    speed = np.maximum(flow / hx.cross_area, mu / hx.outer)
    return LEAKAGE_HEAT * _colburn(speed * hx.outer / mu, hx.pitch / hx.outer) * cp * speed / (
        mu * cp / k) ** (2 / 3)


class PlantLoops:
    """Pumps follow `pump_drive` and `coolant_drive`: above 0 the motor holds this speed, at 0 it
    is off and the pump runs down. `sink_fraction` is the share of the heat sinks in use. Each takes
    one value for all pumps or sinks, or one for each."""

    level = "L1"
    inputs = frozenset({"power"})
    optional_inputs = frozenset(
        {"prompt_power", "decay_power", "sink_fraction", "pump_drive", "coolant_drive"})

    def __init__(self, fuel: Network, core: Core, coolant: Network | None = None, joints=(),
                 fuel_sinks=(), coolant_sinks=(), guess: float = 900.0,
                 max_substep: float = MAX_SUBSTEP, freezing: bool = False):
        """With `freezing` the salts give off and take up their latent heat at the liquidus: the
        state then holds `enthalpy` (h/cp, K) beside the temperature. The solid moves with the
        liquid; no layer on the walls and no change of flow resistance are modelled. `advance` goes on
        from `enthalpy`: whoever changes `temperature` in a state has to change or remove it too."""
        self.freezing = freezing
        self.fuel, self.core, self.coolant = fuel, core, coolant
        self.max_substep, self.guess = max_substep, guess
        self.networks = [n for n in (fuel, coolant) if n]
        self.outputs = frozenset({"fuel_temperature", "graphite_temperature", "mass_flow_rate",
                                  "pipe_flow_rate"} | ({"coolant_temperature"} if coolant else set())
                                 | ({"fuel_solid_fraction"} if freezing else set())
                                 | ({"coolant_solid_fraction"} if freezing and coolant else set()))
        self.births, self.flux = core.births(fuel), core.flux(fuel)
        self.core_cells = fuel.cells[core.pipe]
        self.core_pipe = [p.name for p in fuel.pipes].index(core.pipe)
        self.core_mesh = Mesh("core", [fuel.pipes[self.core_pipe].volume])
        self.graphite_mesh = Mesh("graphite", fuel.volumes[self.core_cells])
        self.fuel_mesh = Mesh("fuel_network", fuel.volumes)
        self.pipe_mesh = Mesh("fuel_pipes", [p.volume for p in fuel.pipes])
        if coolant:
            self.coolant_mesh = Mesh("coolant_network", coolant.volumes)

        # one vector: fuel, graphite, tube walls, coolant
        count = self.flux.size
        n = fuel.size
        self.at_graphite = slice(n, n + count)
        self.joints, at = [], n + count
        for joint in joints:
            hot, cold = fuel.cells[joint.fuel], coolant.cells[joint.coolant]
            cells = hot.stop - hot.start
            if cells != cold.stop - cold.start:
                raise ValueError(f"{joint.fuel} and {joint.coolant} need the same number of cells")
            self.joints.append((joint, np.arange(hot.start, hot.stop), np.arange(at, at + cells),
                                np.arange(cold.start, cold.stop)[::-1]))
            at += cells
        self.at_coolant = slice(at, at + (coolant.size if coolant else 0))
        self.size = self.at_coolant.stop
        self.capacity = np.empty(self.size)
        self.capacity[:n] = fuel.cell_mass * fuel.salt.heat_capacity(guess)
        self.capacity[self.at_graphite] = core.graphite_capacity / count
        for joint, _, wall, _ in self.joints:
            x = joint.exchanger
            metal = math.pi / 4 * (x.outer**2 - x.inner**2) * x.length * x.tubes
            self.capacity[wall] = metal * WALL_HEAT_CAPACITY / wall.size
        if coolant:
            self.capacity[self.at_coolant] = coolant.cell_mass * coolant.salt.heat_capacity(guess)
        # cells that can freeze: the liquidus, and the latent heat over the heat capacity, K
        self.liquidus, self.latent = np.zeros(self.size), np.zeros(self.size)
        if freezing:
            for network, cells in zip(self.networks, (slice(0, n), self.at_coolant), strict=False):
                if network.salt.fusion is None:
                    raise ValueError(f"{network.salt.name}: no source for its latent heat")
                self.liquidus[cells] = network.salt.liquidus
                self.latent[cells] = network.salt.fusion / network.salt.heat_capacity(guess)
        self.sink, self.sink_heat = np.zeros(self.size), np.zeros(self.size)
        self.sink_of = np.zeros(self.size, dtype=int)  # which one, in the order given, fuel first
        self.sinks = 0
        for network, sinks, offset in ((fuel, fuel_sinks, 0), (coolant, coolant_sinks, at)):
            for sink in sinks:
                cells = network.cells[sink.pipe]
                share = sink.conductance / (cells.stop - cells.start)
                if self.sink[offset + cells.start]:
                    raise ValueError(f"pipe {sink.pipe} has two sinks")
                self.sink_of[offset + cells.start : offset + cells.stop] = self.sinks
                self.sinks += 1
                self.sink[offset + cells.start : offset + cells.stop] += share
                self.sink_heat[offset + cells.start : offset + cells.stop] += share * sink.temperature

    # --- freezing ---

    def _enthalpy(self, x):
        return np.where(x >= self.liquidus, x, x - self.latent)

    def _temperature(self, q):
        mushy = np.where(q > self.liquidus - self.latent, self.liquidus, q + self.latent)
        return np.where(q >= self.liquidus, q, mushy)

    def _solid(self, q):
        return np.clip((self.liquidus - q) / np.where(self.latent > 0, self.latent, 1), 0.0, 1.0) * (self.latent > 0)

    # --- heat ---

    def _links(self, x, flows) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Pairs of cells that exchange heat, and W/K between them."""
        core = np.arange(self.core_cells.start, self.core_cells.stop)
        graphite = np.arange(self.at_graphite.start, self.at_graphite.stop)
        links = [(core, graphite, np.full(core.size, self.core.conductance / core.size))]
        for joint, hot, wall, cold in self.joints:
            hx = joint.exchanger
            area = hx.area * hx.correction / wall.size
            solid = wall_resistance(hx.outer, hx.inner, hx.wall_conductivity) / 2  # to its middle
            sides = [(self.fuel, hot, hot, flows[0]),
                     (self.coolant, cold, self.at_coolant.start + cold, flows[-1])]
            (inner, cells, at_inner, flow), (outer, others, at_outer, across) = (
                sides if joint.fuel_in_tubes else sides[::-1])
            inside = _inside(hx, inner.salt, x[at_inner], abs(flow[inner.pipe_of[cells[0]]]))
            outside = _outside(hx, outer.salt, x[at_outer], abs(across[outer.pipe_of[others[0]]]))
            links.append((at_inner, wall, area / (hx.outer / hx.inner / inside + solid + joint.fouling)))
            links.append((wall, at_outer, area / (1 / outside + solid)))
        return links

    def _made(self, inputs) -> np.ndarray:
        """Heat made in each cell, W."""
        power = self._given(inputs, "power", 0.0)
        prompt = self._given(inputs, "prompt_power", power)
        decay = self._given(inputs, "decay_power", 0.0)
        in_graphite = self.core.graphite_fraction * power
        out = np.zeros(self.size)
        volumes = self.fuel.volumes
        out[: self.fuel.size] = (prompt - in_graphite) * self.births + decay * volumes / volumes.sum()
        out[self.at_graphite] = in_graphite * self.flux
        return out

    def _given(self, inputs, name, default):
        return float(inputs[name].values[0]) if name in inputs else default

    def _share(self, inputs) -> np.ndarray:
        """`sink_fraction` at each cell: one value for all sinks or one for each."""
        given = inputs["sink_fraction"].values if "sink_fraction" in inputs else np.ones(1)
        if given.size not in (1, self.sinks) or np.any(given < 0):
            raise ValueError(f"sink_fraction: need 1 or {self.sinks} values >= 0, got {given}")
        return np.broadcast_to(given, max(self.sinks, 1))[self.sink_of]

    def _drives(self, inputs):
        out = []
        for network, name in zip(self.networks, ("pump_drive", "coolant_drive"), strict=False):
            given = inputs[name].values if name in inputs else np.ones(1)
            count = len(network.pumps)
            if given.size not in (1, count) or np.any(given < 0):
                raise ValueError(f"{name}: need 1 or {count} values >= 0, got {given}")
            out.append(np.broadcast_to(given, count))
        return out

    def _exchange(self, x, links, share):
        """Heat into each cell from its neighbours and sinks, W; and what the sinks take."""
        heat = np.zeros(self.size)
        for a, b, conductance in links:
            passed = conductance * (x[b] - x[a])
            heat[a] += passed
            heat[b] -= passed
        taken = share * (self.sink * x - self.sink_heat)
        return heat - taken, taken.sum()

    def _transport(self, x, flows):
        out = np.zeros(self.size)
        out[: self.fuel.size] = self.fuel.transport(x[: self.fuel.size], flows[0])
        if self.coolant:
            out[self.at_coolant] = self.coolant.transport(x[self.at_coolant], flows[1])
        return out

    # --- contract ---

    def _result(self, x, loops, speeds, q=None):
        flows = self.fuel.flows(loops[0])
        fields = {
            "fuel_temperature": Field("fuel_temperature", x[: self.fuel.size], self.fuel_mesh),
            "graphite_temperature": Field("graphite_temperature", x[self.at_graphite], self.graphite_mesh),
            "mass_flow_rate": Field("mass_flow_rate", [flows[self.core_pipe]], self.core_mesh),
            "pipe_flow_rate": Field("pipe_flow_rate", flows, self.pipe_mesh),
        }
        state = {"temperature": x, "fuel_loops": loops[0], "fuel_speeds": speeds[0]}
        if self.coolant:
            fields["coolant_temperature"] = Field(
                "coolant_temperature", x[self.at_coolant], self.coolant_mesh)
            state |= {"coolant_loops": loops[1], "coolant_speeds": speeds[1]}
        if self.freezing:
            q = self._enthalpy(x) if q is None else q
            state["enthalpy"] = q
            solid = self._solid(q)
            fields["fuel_solid_fraction"] = Field(
                "fuel_solid_fraction", solid[: self.fuel.size], self.fuel_mesh)
            if self.coolant:
                fields["coolant_solid_fraction"] = Field(
                    "coolant_solid_fraction", solid[self.at_coolant], self.coolant_mesh)
        return state, fields

    def _split(self, x):
        return [x[: self.fuel.size]] + ([x[self.at_coolant]] if self.coolant else [])

    def solve_steady(self, inputs):
        with warnings.catch_warnings():  # trial temperatures may leave the range of the salt data
            warnings.simplefilter("ignore", SaltRangeWarning)
            state, fields = self._solve(inputs)
        if self.freezing and np.any(state["temperature"] < self.liquidus):
            raise ValueError("salt would freeze in this steady state; the solver knows no latent heat")
        for network, t in zip(self.networks, self._split(state["temperature"]), strict=True):
            network.salt.density(t)  # warns if the solution does
        return state, fields

    def _solve(self, inputs):
        made, drives = self._made(inputs), self._drives(inputs)
        share = self._share(inputs)
        if not np.any(share * self.sink):
            raise ValueError("a steady temperature needs a heat sink")
        x = np.full(self.size, float(self.guess))
        if not any(d.any() for d in drives):  # something has to start the flow
            x[: self.fuel.size] += 50 * np.sign(self.fuel.rise)
            if self.coolant:
                x[self.at_coolant] += 50 * np.sign(self.coolant.rise)
        loops, correction, taken = [None] * len(self.networks), np.zeros(self.size), 1.0
        for iteration in range(400):
            loops = [n.steady_flow(t, d, start=s) for n, t, d, s in
                     zip(self.networks, self._split(x), drives, loops, strict=True)]
            flows = [n.flows(f) for n, f in zip(self.networks, loops, strict=True)]
            matrix = np.zeros((self.size, self.size))
            matrix[: self.fuel.size, : self.fuel.size] = self.fuel.matrix(flows[0])
            if self.coolant:
                matrix[self.at_coolant, self.at_coolant] = self.coolant.matrix(flows[1])
            upwind = matrix.copy()
            for a, b, conductance in self._links(x, flows):
                for i, j in ((a, b), (b, a)):
                    matrix[i, j] += conductance / self.capacity[i]
                    matrix[i, i] -= conductance / self.capacity[i]
            matrix[np.diag_indices(self.size)] -= share * self.sink / self.capacity
            correction = self._transport(x, flows) - upwind @ x if iteration else correction
            new = np.linalg.solve(matrix, -(made + share * self.sink_heat) / self.capacity - correction)
            # by buoyancy alone temperatures and flow chase each other: take part of the change
            change = np.max(np.abs(new - x))
            taken = 0.5 if iteration > 20 or not all(d.all() for d in drives) else 1.0
            x = x + taken * (new - x)
            if change < 1e-10 * x.max():
                return self._result(x, loops, [np.array(d, dtype=float) for d in drives])
        raise RuntimeError(f"no steady state of the plant after 400 iterations, last change {change:.3g} K")

    def advance(self, state, inputs, dt, ledger=None):
        """Second order for temperatures, flow implicit, in substeps of at most half a cell of
        travel. `ledger` collects the heat made and taken out in each substep, J."""
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        made, drives = self._made(inputs), self._drives(inputs)
        share = self._share(inputs)
        x = np.array(state["temperature"])
        # what is carried and stored: the temperature, or h/cp where salt may freeze
        q = x
        if self.freezing:
            q = np.array(state["enthalpy"]) if "enthalpy" in state else self._enthalpy(x)
        names = ("fuel", "coolant")[: len(self.networks)]
        loops = [np.array(state[f"{n}_loops"]) for n in names]
        speeds = [np.array(state[f"{n}_speeds"]) for n in names]
        left = dt
        while left > 1e-9 * dt:
            flows = [n.flows(f) for n, f in zip(self.networks, loops, strict=True)]
            links = self._links(x, flows)
            # W/K on each cell over its heat capacity
            pull = share * self.sink
            for a, b, conductance in links:
                pull = pull + np.bincount(a, conductance, self.size) + np.bincount(b, conductance, self.size)
            fastest = max([n.travel_rate(f) / 0.5 for n, f in zip(self.networks, flows, strict=True)]
                          + [1 / self.max_substep, float(np.max(pull / self.capacity)) / 0.5])
            h = left / max(math.ceil(left * fastest - 1e-9), 1)
            for i, network in enumerate(self.networks):
                speeds[i] = np.array([
                    drive if drive > 0 else network.pipes[p].pump[1].coast(speed, h)
                    for drive, speed, p in zip(drives[i], speeds[i], network.pumps, strict=True)])
                loops[i] = network.advance_flow(loops[i], self._split(x)[i], speeds[i], h)
            flows = [n.flows(f) for n, f in zip(self.networks, loops, strict=True)]

            def change(y, flows=flows, links=links):
                heat, taken = self._exchange(self._temperature(y) if self.freezing else y, links, share)
                return self._transport(y, flows) + (heat + made) / self.capacity, taken

            first, out1 = change(q)
            trial = q + h * first
            second, out2 = change(trial)
            q = 0.5 * (q + trial + h * second)
            x = self._temperature(q) if self.freezing else q
            if ledger is not None:
                ledger.append((h * made.sum(), h * (out1 + out2) / 2))
            left -= h
        return self._result(x, loops, speeds, q)
