"""L0 thermal hydraulics: well-mixed core salt, one graphite node and optionally the loop."""

import numpy as np

from minor.core.fields import Field
from minor.core.mesh0d import core_mesh
from minor.core.registry import register
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt


class LumpedLoop:
    """The core inlet temperature is fixed, standing for an ideal heat sink, also in transients."""

    level = "L0"
    inputs = frozenset({"power"})
    optional_inputs = frozenset({"prompt_power", "decay_power", "flow_fraction"})
    outputs = frozenset({"fuel_temperature", "graphite_temperature"})

    def __init__(self, reactor: str, salt: str = "msre_fuel"):
        data = load_reactor(reactor)
        fuel = load_salt(salt)
        self.mesh = core_mesh(data, fuel)
        self.inlet = data["core_inlet_temperature"].value
        self.capacity_rate = data["fuel_mass_flow_rate"].value * fuel.heat_capacity(self.inlet)
        self.graphite_fraction = data["graphite_heat_fraction"].value
        self.conductance = data["graphite_fuel_conductance"].value
        self.fuel_capacity = data["fuel_mass_core"].value * fuel.heat_capacity(self.inlet)
        self.graphite_capacity = (
            data["graphite_mass"].value * data["graphite_heat_capacity"].value
        )
        core, loop = data["core_residence_time"].value, data["loop_residence_time"].value
        self.core_share = core / (core + loop)  # of the decay heat, spread with the salt

    def _heat(self, inputs):
        """Heat into core salt, graphite and external loop, in W."""
        power = inputs["power"].values
        prompt = inputs["prompt_power"].values if "prompt_power" in inputs else power
        decay = inputs["decay_power"].values if "decay_power" in inputs else 0 * power
        graphite = self.graphite_fraction * power
        salt = prompt - graphite + self.core_share * decay
        return salt, graphite, (1 - self.core_share) * decay

    def _fields(self, **values):
        fields = {name: Field(name, value, self.mesh) for name, value in values.items()}
        return dict(values), fields

    def solve_steady(self, inputs):
        salt, graphite_heat, _ = self._heat(inputs)  # the ideal sink takes the loop heat
        fuel = self.inlet + (salt + graphite_heat) / (2 * self.capacity_rate)
        graphite = fuel + graphite_heat / self.conductance
        return self._fields(fuel_temperature=fuel, graphite_temperature=graphite)

    def advance(self, state, inputs, dt):
        """One backward Euler step of the salt and graphite heat balances."""
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        salt, graphite_heat, _ = self._heat(inputs)
        h = self.conductance
        flow = 2 * self.capacity_rate
        if "flow_fraction" in inputs:
            flow = flow * inputs["flow_fraction"].values
        fuel_store, graphite_store = self.fuel_capacity / dt, self.graphite_capacity / dt
        a, d = fuel_store + h + flow, graphite_store + h
        b = fuel_store * state["fuel_temperature"] + salt + flow * self.inlet
        e = graphite_store * state["graphite_temperature"] + graphite_heat
        fuel = (b * d + h * e) / (a * d - h * h)
        graphite = (e + h * fuel) / d
        return self._fields(fuel_temperature=fuel, graphite_temperature=graphite)


class LumpedPlant(LumpedLoop):
    """Adds the external loop as one mixed node, which a heat sink cools.

    The sink is a conductance to the mean coolant salt temperature, sized so that design
    power gives the design core inlet temperature. `sink_fraction` scales it.
    """

    optional_inputs = LumpedLoop.optional_inputs | {"sink_fraction"}
    outputs = LumpedLoop.outputs | {"inlet_temperature"}

    def __init__(self, reactor: str, salt: str = "msre_fuel"):
        super().__init__(reactor, salt)
        data = load_reactor(reactor)
        self.sink = data["coolant_salt_temperature"].value
        self.sink_conductance = data["thermal_power"].value / (self.inlet - self.sink)
        self.loop_capacity = data["fuel_mass_loop"].value * load_salt(salt).heat_capacity(
            self.inlet
        )

    def solve_steady(self, inputs):
        salt, graphite_heat, loop = self._heat(inputs)
        inlet = self.sink + (salt + graphite_heat + loop) / self.sink_conductance
        fuel = inlet + (salt + graphite_heat) / (2 * self.capacity_rate)
        graphite = fuel + graphite_heat / self.conductance
        return self._fields(
            fuel_temperature=fuel, graphite_temperature=graphite, inlet_temperature=inlet
        )

    def advance(self, state, inputs, dt):
        """One backward Euler step of the three heat balances."""
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        salt, graphite_heat, loop_heat = self._heat(inputs)
        flow = inputs["flow_fraction"].values[0] if "flow_fraction" in inputs else 1.0
        share = inputs["sink_fraction"].values[0] if "sink_fraction" in inputs else 1.0
        if not share >= 0:
            raise ValueError(f"sink fraction must be >= 0, got {share}")
        transport, h = flow * self.capacity_rate, self.conductance
        sink = share * self.sink_conductance
        stores = np.array([self.fuel_capacity, self.graphite_capacity, self.loop_capacity]) / dt
        # unknowns: fuel, graphite, inlet
        matrix = np.diag(stores) + np.array(
            [
                [h + 2 * transport, -h, -2 * transport],
                [-h, h, 0],
                [-2 * transport, 0, 2 * transport + sink],
            ]
        )
        old = [state[k][0] for k in ("fuel_temperature", "graphite_temperature", "inlet_temperature")]
        heat = np.array([salt[0], graphite_heat[0], loop_heat[0] + sink * self.sink])
        fuel, graphite, inlet = np.linalg.solve(matrix, stores * old + heat)
        return self._fields(
            fuel_temperature=np.array([fuel]),
            graphite_temperature=np.array([graphite]),
            inlet_temperature=np.array([inlet]),
        )


register("thermal", "lumped_loop", LumpedLoop)
register("thermal", "lumped_plant", LumpedPlant)
