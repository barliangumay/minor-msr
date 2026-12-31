"""L1 thermal hydraulics: salt temperature along the loop, graphite beside the core."""

import math

import numpy as np

from minor.components.loop import graphite_mesh, loop_mesh, steady, transport
from minor.core.fields import Field
from minor.core.mesh0d import core_mesh
from minor.core.registry import register
from minor.data.loop import load_loop
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt
from minor.thermal.friction import pipe, tube_bank

MAX_SUBSTEP = 0.5  # s
INLETS = ("sink", "prescribed")
FLOWS = ("prescribed", "momentum")
GRAVITY = 9.80665  # m/s^2


class Loop1D:
    """`inlet = "sink"`: the heat exchanger passes heat to the coolant salt, sized so that
    design power gives the design core inlet temperature. `inlet = "prescribed"`: the salt
    leaves the heat exchanger at `inlet_temperature`, as measured in a test.

    `flow = "prescribed"`: the salt moves at `flow_fraction` of the design flow.
    `flow = "momentum"`: the flow follows from one momentum balance round the loop,

        sum(L/A) dmdot/dt = pump_fraction^2 dp_design - K(Re) mdot^2 - g sum(rho dz),

    where the pump alone gives the design flow. K grows at low flow by the friction laws of the
    losses in the loop data; without such data it is constant. Reverse flow is not modelled.

    Fission heat follows the fission shares of the loop parts, decay heat the salt volume.
    """

    level = "L1"
    inputs = frozenset({"power"})

    def __init__(
        self,
        reactor: str,
        cells: int = 200,
        inlet: str = "sink",
        extrapolation: float = 0.0889,
        salt: str = "msre_fuel",
        flow: str = "prescribed",
        inlet_temperature: float | None = None,
        pump_fraction: float = 1.0,
        max_substep: float = MAX_SUBSTEP,
    ):
        if inlet not in INLETS:
            raise ValueError(f"inlet must be one of {list(INLETS)}, got {inlet!r}")
        if flow not in FLOWS:
            raise ValueError(f"flow must be one of {list(FLOWS)}, got {flow!r}")
        data, fuel = load_reactor(reactor), load_salt(salt)
        self.flow_mode = flow
        self.density = fuel.density
        self.inlet_mode = inlet
        self.optional_inputs = frozenset(
            {"prompt_power", "decay_power"}
            | {"flow_fraction" if flow == "prescribed" else "pump_fraction"}
            | {"sink_fraction" if inlet == "sink" else "inlet_temperature"}
        )
        self.outputs = frozenset(
            {"fuel_temperature", "graphite_temperature", "mass_flow_rate"}
            | ({"inlet_temperature"} if inlet == "sink" else set())
        )
        loop = load_loop(data.loop or reactor)
        self.mesh, self.parts = loop_mesh(loop, cells)
        self.graphite_mesh = graphite_mesh(self.mesh, self.parts)
        self.flow_mesh = core_mesh(data, fuel)
        self.core = self.parts["core"]
        count = self.core.stop - self.core.start

        self.inlet = data["core_inlet_temperature"].value
        self.mass_flow = data["fuel_mass_flow_rate"].value
        # used when no module or disturbance gives the field
        self.held_temperature = self.inlet if inlet_temperature is None else inlet_temperature
        self.pump_fraction = pump_fraction
        if not max_substep > 0:
            raise ValueError(f"max_substep must be > 0 s, got {max_substep}")
        self.max_substep = max_substep
        heat_capacity = fuel.heat_capacity(self.inlet)
        self.capacity_rate = self.mass_flow * heat_capacity  # W/K at design flow
        self.cell_mass = fuel.density(self.inlet) * self.mesh.volumes[0]
        self.cell_capacity = self.cell_mass * heat_capacity

        height = loop.parts[0].length
        z = (np.arange(count) + 0.5) * height / count
        self.flux = np.sin(np.pi * (z + extrapolation) / (height + 2 * extrapolation))
        self.flux /= self.flux.sum()
        self.fission_share = np.zeros(self.mesh.volumes.size)
        for part in loop.parts:
            cells_of_part = self.parts[part.name]
            size = cells_of_part.stop - cells_of_part.start
            shape = self.flux if part.name == "core" else np.full(size, 1 / size)
            self.fission_share[cells_of_part] = part.fission_fraction * shape

        self.graphite_fraction = data["graphite_heat_fraction"].value
        self.conductance = data["graphite_fuel_conductance"].value / count  # per cell, W/K
        self.graphite_capacity = (
            data["graphite_mass"].value * data["graphite_heat_capacity"].value / count
        )

        self.coolant = data["coolant_salt_temperature"].value
        hx = self.parts["heat_exchanger"]
        design = data["thermal_power"].value
        # salt leaves the exchanger colder than it enters the core: the downcomer and lower
        # plenum fissions warm it on the way
        after = sum(
            part.fission_fraction
            for part in loop.parts[[p.name for p in loop.parts].index("heat_exchanger") + 1 :]
        )
        cold = self.inlet - (1 - self.graphite_fraction) * after * design / self.capacity_rate
        warm = cold + design / self.capacity_rate - self.coolant
        total = self.capacity_rate * math.log(warm / (cold - self.coolant))
        self.sink_conductance = np.zeros(self.mesh.volumes.size)
        self.sink_conductance[hx] = total / (hx.stop - hx.start)

        # pressures for the momentum balance
        self.rise = np.zeros(self.mesh.volumes.size)
        self.inertance = 0.0  # sum of length / flow area, 1/m
        for part in loop.parts:
            cells_of_part = self.parts[part.name]
            self.rise[cells_of_part] = part.rise / (cells_of_part.stop - cells_of_part.start)
            self.inertance += part.length**2 / part.volume
        self.pump_pressure = fuel.density(self.inlet) * GRAVITY * loop.pump_head
        self.resistance = self.pump_pressure / self.mass_flow**2  # K at design flow
        self.viscosity = fuel.viscosity
        self.losses = loop.losses
        self.pump_head = loop.pump_head

    def _growth(self, flow: float, salt: np.ndarray) -> float:
        """K at this flow and mean salt temperature over K at design flow."""
        # below this flow everything is laminar and nothing moves: only avoids Re = 0
        share = max(flow / self.mass_flow, 1e-5)
        thinner = self.viscosity(self.inlet) / self.viscosity(float(salt.mean()))
        growth = 1.0
        for loss in self.losses:
            if loss.law == "constant":
                continue
            reynolds = loss.reynolds * share * thinner
            if loss.law == "pipe":
                change = pipe(reynolds) / pipe(loss.reynolds)
            else:
                change = tube_bank(reynolds, loss.pitch_ratio) / tube_bank(
                    loss.reynolds, loss.pitch_ratio
                )
            growth += loss.head / self.pump_head * (change - 1)
        return growth

    def friction(self, flow: float, salt: np.ndarray) -> float:
        """Pressure lost round the loop, in Pa."""
        return self.resistance * self._growth(flow, salt) * flow**2

    def buoyancy(self, salt: np.ndarray) -> float:
        """Driving pressure from the density differences round the loop, in Pa."""
        return float(-GRAVITY * np.dot(self.density(salt), self.rise))

    def _pump(self, inputs) -> float:
        speed = self._given(inputs, "pump_fraction", self.pump_fraction)
        if not 0 <= speed < math.inf:
            raise ValueError(f"pump fraction must be finite and >= 0, got {speed}")
        return speed**2 * self.pump_pressure

    def _given(self, inputs, name: str, default: float) -> float:
        return float(inputs[name].values[0]) if name in inputs else default

    def _heat(self, inputs):
        """Heat into each salt cell and each graphite cell, in W."""
        power = self._given(inputs, "power", 0.0)
        prompt = self._given(inputs, "prompt_power", power)
        decay = self._given(inputs, "decay_power", 0.0)
        graphite = self.graphite_fraction * power * self.flux
        salt = (prompt - self.graphite_fraction * power) * self.fission_share
        return salt + decay * self.mesh.volumes / self.mesh.volumes.sum(), graphite

    def _flow(self, inputs) -> float:
        fraction = self._given(inputs, "flow_fraction", 1.0)
        if not fraction >= 0:
            raise ValueError(f"flow fraction must be >= 0, got {fraction}")
        return fraction * self.mass_flow

    def _sink(self, inputs) -> np.ndarray:
        share = self._given(inputs, "sink_fraction", 1.0)
        if not share >= 0:
            raise ValueError(f"sink fraction must be >= 0, got {share}")
        return share * self.sink_conductance

    def _fields(self, salt: np.ndarray, graphite: np.ndarray, flow: float):
        fields = {
            "fuel_temperature": Field("fuel_temperature", salt, self.mesh),
            "graphite_temperature": Field("graphite_temperature", graphite, self.graphite_mesh),
            "mass_flow_rate": Field("mass_flow_rate", [flow], self.flow_mesh),
        }
        if self.inlet_mode == "sink":  # the salt arriving at the core
            fields["inlet_temperature"] = Field("inlet_temperature", [salt[-1]], self.flow_mesh)
        return {"salt": salt, "graphite": graphite, "flow": np.array(flow)}, fields

    def solve_steady(self, inputs):
        salt_heat, graphite_heat = self._heat(inputs)
        if self.flow_mode == "prescribed":
            flow = self._flow(inputs)
        else:
            flow = self._balanced_flow(inputs)
            if flow == 0:  # no heat and no pump: nothing sets a profile
                rest = self._given(inputs, "inlet_temperature", self.held_temperature)
                salt = np.full(self.mesh.volumes.size, rest)
                if self.inlet_mode == "sink":  # the sink still cools what stands in it
                    salt[self._sink(inputs) > 0] = self.coolant
                return self._fields(salt, salt[self.core].copy(), 0.0)
        return self._temperatures(inputs, salt_heat, graphite_heat, flow)

    def _balanced_flow(self, inputs) -> float:
        """The flow at which pump, buoyancy and friction cancel, by bisection."""
        salt_heat, graphite_heat = self._heat(inputs)
        pump = self._pump(inputs)
        if pump == 0 and not (salt_heat.any() or graphite_heat.any()):
            return 0.0

        def surplus(flow):
            state, _ = self._temperatures(inputs, salt_heat, graphite_heat, flow)
            return pump + self.buoyancy(state["salt"]) - self.friction(flow, state["salt"])

        # walk in from large flows, so the salt is never tried absurdly hot
        high = 2 * self.mass_flow
        while surplus(high) > 0:
            high *= 2
        low = high / 2
        while not surplus(low) > 0:
            low, high = low / 2, low
            if low < 1e-6 * self.mass_flow:
                raise ValueError("no forward flow balances this loop: reverse flow is not modelled")
        while high - low > 1e-10 * high:
            middle = 0.5 * (low + high)
            low, high = (middle, high) if surplus(middle) > 0 else (low, middle)
        return 0.5 * (low + high)

    def _pushed(self, flow: float, force: float, h: float, growth: float) -> float:
        """The flow after `h`, friction taken at the new flow, so it cannot overshoot."""
        push = flow + h * force / self.inertance
        if push < -1e-6 * self.mass_flow:
            raise ValueError("the flow turned round: reverse flow is not modelled")
        friction = h * self.resistance * growth / self.inertance
        return 2 * max(push, 0.0) / (1 + math.sqrt(1 + 4 * friction * max(push, 0.0)))

    def _temperatures(self, inputs, salt_heat, graphite_heat, flow):
        rate = flow / self.cell_mass
        if not rate > 0:
            raise ValueError(f"a steady temperature needs flow > 0, got {flow} kg/s")
        heat = salt_heat.copy()
        heat[self.core] += graphite_heat  # the graphite passes it all on
        if self.inlet_mode == "sink":
            sink = self._sink(inputs)
            if not sink.sum() > 0:
                raise ValueError("a steady temperature needs a heat sink")
            loss = sink / self.cell_capacity
            source = heat / self.cell_capacity + loss * self.coolant
        else:  # hold the exchanger cells by relaxing them infinitely fast
            hx = self.parts["heat_exchanger"]
            loss = np.zeros(salt_heat.size)
            loss[hx] = 1e9 * rate
            source = heat / self.cell_capacity
            source[hx] = loss[hx] * self._given(inputs, "inlet_temperature", self.held_temperature)
        salt = steady(source, loss, rate)
        graphite = salt[self.core] + graphite_heat / self.conductance
        return self._fields(salt, graphite, flow)

    def advance(self, state, inputs, dt):
        """Second order in time, in substeps of at most half a cell of travel."""
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        salt_heat, graphite_heat = self._heat(inputs)
        momentum = self.flow_mode == "momentum"
        if momentum:
            flow, pump = float(state["flow"]), self._pump(inputs)
        else:
            flow = self._flow(inputs)
        core = self.core
        prescribed = self.inlet_mode == "prescribed"
        if prescribed:
            hx = self.parts["heat_exchanger"]
            held = self._given(inputs, "inlet_temperature", self.held_temperature)
            sink = np.zeros(salt_heat.size)
        else:
            sink = self._sink(inputs)

        def change(salt, graphite, rate):
            exchange = self.conductance * (graphite - salt[core])
            heat = salt_heat - sink * (salt - self.coolant)
            heat[core] += exchange
            warming = transport(salt, rate) + heat / self.cell_capacity
            if prescribed:
                warming[hx] = 0.0
            return warming, (graphite_heat - exchange) / self.graphite_capacity

        salt, graphite = np.array(state["salt"]), np.array(state["graphite"])
        if prescribed:
            salt[hx] = held
        slowest = float(sink.max()) / self.cell_capacity
        left = dt
        while left > 1e-9 * dt:
            # at most half a cell of travel, with the flow at the start of the substep
            fastest = max(flow / self.cell_mass / 0.5, 1 / self.max_substep, slowest)
            h = left / max(math.ceil(left * fastest - 1e-9), 1)
            if momentum:
                force, growth = pump + self.buoyancy(salt), self._growth(flow, salt)
                while True:
                    flow_new = self._pushed(flow, force, h, growth)
                    if flow_new / self.cell_mass * h <= 0.5 + 1e-9:
                        break
                    h *= 0.45 * self.cell_mass / (flow_new * h)  # the flow grew in this substep
                flow = flow_new
            rate = flow / self.cell_mass
            d_salt, d_graphite = change(salt, graphite, rate)
            s1, g1 = salt + h * d_salt, graphite + h * d_graphite
            d_salt, d_graphite = change(s1, g1, rate)
            salt = 0.5 * (salt + s1 + h * d_salt)
            graphite = 0.5 * (graphite + g1 + h * d_graphite)
            left -= h
        return self._fields(salt, graphite, flow)


register("thermal", "loop_1d", Loop1D)
