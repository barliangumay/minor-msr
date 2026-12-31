"""L1 neutronics: point kinetics with precursors carried round a 1D loop.

Precursors are born where the fissions are: along the core with a sine shaped flux, and
evenly in the downcomer and the plenums, with the shares of ORNL-TM-730, table 3.3. Where
they decay they are worth as much as the fission density per salt volume there.
Temperatures are read in the core, weighted with the flux squared along the axis; the rise above
the inlet of the core is multiplied by the radial weight of the reactor file.
"""

import math

import numpy as np

from minor.components.loop import loop_mesh, march, steady, transport
from minor.core.fields import Field
from minor.core.mesh0d import core_mesh
from minor.core.registry import register
from minor.data.loop import load_loop
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt

MAX_SUBSTEP = 0.01  # s, for the power equation


class PointKinetics1D:
    """`extrapolation` is added to each end of the core for the sine shaped flux, in m
    (3.5 in, ORNL-TM-730). With `hold_power` the power stays and `reactivity` is what a
    control rod has to supply, as in the zero power pump tests.
    """

    level = "L1"
    inputs = frozenset({"fuel_temperature", "graphite_temperature"})
    optional_inputs = frozenset(
        {"mass_flow_rate", "flow_fraction", "inserted_reactivity", "xenon_reactivity"}
    )
    outputs = frozenset({"power", "reactivity"})

    def __init__(
        self,
        reactor: str,
        cells: int = 200,
        extrapolation: float = 0.0889,
        power: float | None = None,
        hold_power: bool = False,
        salt: str = "msre_fuel",
        max_substep: float = MAX_SUBSTEP,
    ):
        data, fuel = load_reactor(reactor), load_salt(salt)
        if not max_substep > 0:
            raise ValueError(f"max_substep must be > 0 s, got {max_substep}")
        self.max_substep = max_substep
        power = data["thermal_power"].value if power is None else power
        if not (math.isfinite(power) and power >= 0):
            raise ValueError(f"power must be finite and >= 0 W, got {power}")
        if hold_power and power == 0:
            raise ValueError("hold_power needs a power above 0 W")
        if not 0 <= extrapolation < math.inf:
            raise ValueError(f"extrapolation must be >= 0 m, got {extrapolation}")
        self.power, self.hold_power = float(power), hold_power
        loop = load_loop(data.loop or reactor)
        self.mesh, parts = loop_mesh(loop, cells)
        self.core = parts["core"]
        self.power_mesh = core_mesh(data, fuel)
        self.inlet = data["core_inlet_temperature"].value
        self.mass_flow = data["fuel_mass_flow_rate"].value
        self.cell_mass = fuel.density(self.inlet) * self.mesh.volumes[0]
        self.fuel_coefficient = data["fuel_temperature_coefficient"].value
        self.graphite_coefficient = data["graphite_temperature_coefficient"].value
        self.fuel_weight = data.weight("fuel_temperature_radial_weight")
        self.graphite_weight = data.weight("graphite_temperature_radial_weight")
        self.fractions = np.array(data["delayed_fractions"].value)
        self.decay = np.array(data["decay_constants"].value)
        self.generation_time = data["generation_time"].value
        # per core cell, as in `thermal.loop_1d`, for the temperatures without heat
        core_cells = self.core.stop - self.core.start
        self.salt_capacity = self.cell_mass * fuel.heat_capacity(self.inlet)
        self.conductance = data["graphite_fuel_conductance"].value / core_cells
        self.graphite_capacity = (
            data["graphite_mass"].value * data["graphite_heat_capacity"].value / core_cells
        )

        height = loop.parts[0].length
        count = self.core.stop - self.core.start
        z = (np.arange(count) + 0.5) * height / count
        flux = np.sin(np.pi * (z + extrapolation) / (height + 2 * extrapolation))
        self.shape = np.zeros(self.mesh.volumes.size)  # where precursors are born
        for part in loop.parts:
            cells_of_part = parts[part.name]
            local = flux if part.name == "core" else np.ones(cells_of_part.stop - cells_of_part.start)
            self.shape[cells_of_part] = part.fission_fraction * local / local.sum()
        # 1 on average over the places of birth, so stationary fuel loses nothing
        self.importance = self.shape / np.dot(self.shape, self.shape)
        self.weight = flux**2 / np.sum(flux**2)  # for the temperature feedback

    def _rate(self, inputs) -> float:
        """Flow in cells per second."""
        if "mass_flow_rate" in inputs:
            flow = float(inputs["mass_flow_rate"].values[0])
        else:
            fraction = inputs["flow_fraction"].values[0] if "flow_fraction" in inputs else 1.0
            flow = self.mass_flow * float(fraction)
        if not flow >= 0:
            raise ValueError(f"flow must be >= 0, got {flow} kg/s")
        return flow / self.cell_mass

    def _core_values(self, inputs, name: str) -> np.ndarray:
        values = inputs[name].values
        count = self.weight.size
        if values.size == 1:
            return np.full(count, values[0])
        if values.size == count and name == "graphite_temperature":
            return values
        if values.size == self.mesh.volumes.size and name == "fuel_temperature":
            return values[self.core]
        raise ValueError(f"{name}: {values.size} values do not fit a loop of {count} core cells")

    def _unheated(self, salt, graphite, inlet: float, rate: float, dt: float):
        """Core salt and graphite as they would be without any heat: the salt that enters
        is carried up the core and exchanges with the graphite, as in the thermal module."""
        steps = max(math.ceil(dt * max(rate / 0.5, 1 / self.max_substep) - 1e-9), 1)
        h = dt / steps

        def change(salt, graphite):
            exchange = self.conductance * (graphite - salt)
            # one cell of entering salt ahead of the core, to close the periodic scheme
            moved = transport(np.concatenate([[inlet], salt]), rate)[1:]
            moved += exchange / self.salt_capacity
            moved[0] = 0.0  # the first cell is the salt that enters
            return moved, -exchange / self.graphite_capacity

        salt = np.concatenate([[inlet], salt[1:]])
        for _ in range(steps):
            d_salt, d_graphite = change(salt, graphite)
            s1, g1 = salt + h * d_salt, graphite + h * d_graphite
            d_salt, d_graphite = change(s1, g1)
            salt = 0.5 * (salt + s1 + h * d_salt)
            graphite = 0.5 * (graphite + g1 + h * d_graphite)
        return salt, graphite

    def _feedback(self, inputs, unheated) -> float:
        fuel = self._core_values(inputs, "fuel_temperature")
        graphite = self._core_values(inputs, "graphite_temperature")
        total = 0.0
        for coefficient, weight, temperature, without in (
            (self.fuel_coefficient, self.fuel_weight, fuel, unheated[0]),
            (self.graphite_coefficient, self.graphite_weight, graphite, unheated[1]),
        ):
            # the rise made by heat counts with its weight, a front of cold salt does not
            rise = temperature - self.inlet + (weight - 1) * (temperature - without)
            total += coefficient * np.dot(self.weight, rise)
        if "xenon_reactivity" in inputs:
            total += inputs["xenon_reactivity"].values[0]
        return float(total)

    def _source(self, power: float) -> np.ndarray:
        """Precursors born per second, by group and loop cell."""
        source = np.zeros((self.decay.size, self.mesh.volumes.size))
        source[:] = np.outer(self.fractions, self.shape) * power / self.generation_time
        return source

    def _emission(self, precursors: np.ndarray) -> float:
        """Delayed neutrons that count, per second."""
        return float(self.decay @ precursors @ self.importance)

    def _fields(self, power: float, reactivity: float):
        return {
            "power": Field("power", [power], self.power_mesh),
            "reactivity": Field("reactivity", [reactivity], self.power_mesh),
        }

    def solve_steady(self, inputs):
        rate = self._rate(inputs)
        cells = self.mesh.volumes.size
        source = self._source(self.power)
        precursors = np.array(
            [steady(source[g], np.full(cells, decay), rate) for g, decay in enumerate(self.decay)]
        )
        total = self.fractions.sum()
        if self.power > 0:  # reactivity that makes the power stationary
            needed = total - self._emission(precursors) * self.generation_time / self.power
        else:
            unit = self._source(1.0)
            born = [steady(unit[g], np.full(cells, d), rate) for g, d in enumerate(self.decay)]
            needed = total - self._emission(np.array(born)) * self.generation_time
        unheated = np.full((2, self.weight.size), self._core_values(inputs, "fuel_temperature")[0])
        external = needed - self._feedback(inputs, unheated)
        state = {
            "power": np.array([self.power]),
            "precursors": precursors,
            "external_reactivity": np.array([external]),
            "unheated": unheated,
        }
        return state, self._fields(self.power, external)

    def advance(self, state, inputs, dt):
        """Substeps: precursors with the old power, then the power with the new precursors."""
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        rate = self._rate(inputs)
        power = float(state["power"][0])
        precursors = state["precursors"]
        external = float(state["external_reactivity"][0])
        if "inserted_reactivity" in inputs:
            external += float(inputs["inserted_reactivity"].values[0])
        inlet = self._core_values(inputs, "fuel_temperature")[0]
        unheated = np.array(self._unheated(*state["unheated"], inlet, rate, dt))
        feedback = self._feedback(inputs, unheated)
        total, beta = external + feedback, self.fractions.sum()
        decay = self.decay[:, np.newaxis]
        unit = self._source(1.0)
        steps = math.ceil(dt / self.max_substep - 1e-9)
        h = dt / steps
        for _ in range(steps):
            precursors = march(precursors, rate, h, unit * power, decay)
            if self.hold_power:
                continue
            # the new power also feeds the precursors of this substep
            gain = h * self._emission(unit)
            emission = self._emission(precursors) - gain * power
            denominator = 1 - h * (total - beta) / self.generation_time - h * gain
            if denominator <= 0:
                raise ValueError(f"time step {dt} s is too long for a reactivity of {total:.3g}")
            new = (power + h * emission) / denominator
            precursors = precursors + h * unit * (new - power)
            power = new
        if self.hold_power:
            needed = beta - self._emission(precursors) * self.generation_time / power
            inserted = external - float(state["external_reactivity"][0])
            reactivity = needed - feedback - inserted  # what the rod must hold
        else:
            reactivity = external
        new_state = {
            "power": np.array([power]),
            "precursors": precursors,
            "external_reactivity": state["external_reactivity"],
            "unheated": unheated,
        }
        return new_state, self._fields(power, reactivity)


register("neutronics", "point_kinetics_1d", PointKinetics1D)
