"""L1 neutronics of a plant: point kinetics with precursors carried round a network of pipes.

As `point_kinetics_1d`, but the flow of each pipe comes from the thermal module, so loops may
differ and salt may run backwards. Precursors decay outside the core at the worth of the fission
density there, which is zero where no fissions are.
"""

import math

import numpy as np

from minor.components.network import Network
from minor.core.fields import Field, Mesh
from minor.thermal.plant_1d import Core

MAX_SUBSTEP = 0.02  # s, for the power


class PlantKinetics:
    level = "L1"
    inputs = frozenset({"fuel_temperature", "graphite_temperature", "pipe_flow_rate"})
    optional_inputs = frozenset({"inserted_reactivity", "xenon_reactivity"})
    outputs = frozenset({"power", "reactivity"})

    def __init__(self, network: Network, core: Core, power: float, fractions, decay_constants,
                 generation_time: float, fuel_coefficient: float, graphite_coefficient: float,
                 max_substep: float = MAX_SUBSTEP):
        self.network, self.power, self.max_substep = network, float(power), max_substep
        self.fractions, self.decay = np.array(fractions), np.array(decay_constants)
        if self.fractions.shape != self.decay.shape:
            raise ValueError("fractions and decay_constants differ in length")
        self.generation_time = generation_time
        self.coefficients = fuel_coefficient, graphite_coefficient
        self.births = core.births(network)
        density = self.births / network.volumes
        self.importance = density / (self.births @ density)  # 1 on average where they are born
        flux = core.flux(network)
        self.weight = flux**2 / np.sum(flux**2)
        self.cells = network.cells[core.pipe]
        self.mesh = Mesh("core", [network.volumes[self.cells].sum()])
        # born in each cell per second for a power of 1; amounts per cell mass are carried
        self.born = np.outer(self.fractions, self.births) / generation_time / network.cell_mass

    def _emission(self, carried) -> float:
        """Delayed neutrons that count, per second."""
        return float(self.decay @ (carried * self.network.cell_mass) @ self.importance)

    def _feedback(self, inputs) -> float:
        fuel = inputs["fuel_temperature"].values[self.cells]
        graphite = inputs["graphite_temperature"].values
        total = self.coefficients[0] * self.weight @ fuel + self.coefficients[1] * self.weight @ graphite
        if "xenon_reactivity" in inputs:
            total += inputs["xenon_reactivity"].values[0]
        return float(total)

    def _fields(self, power, reactivity):
        return {"power": Field("power", [power], self.mesh),
                "reactivity": Field("reactivity", [reactivity], self.mesh)}

    def _steady_precursors(self, flows) -> np.ndarray:
        upwind, size = self.network.matrix(flows), self.network.size
        inverse = np.array([np.linalg.inv(d * np.eye(size) - upwind) for d in self.decay])
        values = np.einsum("gij,gj->gi", inverse, self.born)
        for _ in range(500):
            correction = self.network.transport(values, flows) - values @ upwind.T
            new = np.einsum("gij,gj->gi", inverse, self.born + correction)
            if np.max(np.abs(new - values)) <= 1e-12 * np.max(np.abs(new)):
                return new
            values = 0.5 * (values + new)
        raise RuntimeError("the precursors did not converge after 500 iterations")

    def solve_steady(self, inputs):
        carried = self._steady_precursors(inputs["pipe_flow_rate"].values)
        lost = self.fractions.sum() - self._emission(carried) * self.generation_time
        external = lost - self._feedback(inputs)  # reactivity that makes the power stationary
        state = {"power": np.array([self.power]), "precursors": carried * self.power,
                 "external_reactivity": np.array([external])}
        return state, self._fields(self.power, external)

    def advance(self, state, inputs, dt):
        """The precursors move with the old power, second order; the power is implicit."""
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        flows = inputs["pipe_flow_rate"].values
        external = float(state["external_reactivity"][0])
        if "inserted_reactivity" in inputs:
            external += float(inputs["inserted_reactivity"].values[0])
        total, beta = external + self._feedback(inputs), self.fractions.sum()
        fastest = max(self.network.travel_rate(flows) / 0.5, 1 / self.max_substep)
        steps = math.ceil(dt * fastest - 1e-9)
        h = dt / steps
        decay = self.decay[:, None]
        power, carried = float(state["power"][0]), state["precursors"]
        gain = h * self._emission(self.born)

        def change(c, power):
            return self.network.transport(c, flows) - decay * c + self.born * power

        for _ in range(steps):
            trial = carried + h * change(carried, power)
            new = 0.5 * (carried + trial + h * change(trial, power))
            # the new power also feeds the precursors of this substep
            emission = self._emission(new) - gain * power
            denominator = 1 - h * (total - beta) / self.generation_time - h * gain
            if denominator <= 0:
                raise ValueError(f"time step {dt} s is too long for a reactivity of {total:.3g}")
            after = (power + h * emission) / denominator
            carried = new + h * self.born * (after - power)
            power = after
        return ({"power": np.array([power]), "precursors": carried,
                 "external_reactivity": state["external_reactivity"]}, self._fields(power, external))
