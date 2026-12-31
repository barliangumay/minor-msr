"""L0 neutronics: point kinetics with delayed neutron precursors that circulate."""

import math

import numpy as np

from minor.core.fields import Field
from minor.core.mesh0d import core_mesh
from minor.core.registry import register
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt


def _removal(decay, core_time, loop_time):
    """Net loss rate of precursors from the core: decay plus outflow not returning."""
    return decay - np.expm1(-decay * loop_time) / core_time


def circulation_loss(fractions, decay, core_time: float, loop_time: float) -> float:
    """Reactivity lost because part of the precursors decay outside the core."""
    fractions, decay = np.asarray(fractions), np.asarray(decay)
    return float(np.sum(fractions * (1 - decay / _removal(decay, core_time, loop_time))))


class PointKineticsDrift:
    """Point kinetics, starting from the steady state at a given power.

    The output `reactivity` is the external reactivity (rods, fuel loading) needed to stay
    critical, referenced to stationary fuel at zero power and core inlet temperature.
    """

    level = "L0"
    inputs = frozenset({"fuel_temperature", "graphite_temperature"})
    optional_inputs = frozenset({"xenon_reactivity", "inlet_temperature"})
    outputs = frozenset({"power", "reactivity"})

    def __init__(self, reactor: str, power: float | None = None, salt: str = "msre_fuel"):
        data = load_reactor(reactor)
        power = data["thermal_power"].value if power is None else power
        if not (math.isfinite(power) and power >= 0):
            raise ValueError(f"power must be finite and >= 0 W, got {power}")
        self.power = float(power)
        self.mesh = core_mesh(data, load_salt(salt))
        self.inlet = data["core_inlet_temperature"].value
        self.fuel_coefficient = data["fuel_temperature_coefficient"].value
        self.graphite_coefficient = data["graphite_temperature_coefficient"].value
        self.fuel_weight = data.weight("fuel_temperature_weight")
        self.graphite_weight = data.weight("graphite_temperature_weight")
        self.fractions = np.array(data["delayed_fractions"].value)
        self.decay = np.array(data["decay_constants"].value)
        self.generation_time = data["generation_time"].value
        self.core_time = data["core_residence_time"].value
        self.loop_time = data["loop_residence_time"].value
        # the heat balances of `thermal.lumped_loop`, for the temperatures without heat
        heat_capacity = load_salt(salt).heat_capacity(self.inlet)
        self.capacity_rate = data["fuel_mass_flow_rate"].value * heat_capacity
        self.conductance = data["graphite_fuel_conductance"].value
        self.capacities = (
            data["fuel_mass_core"].value * heat_capacity,
            data["graphite_mass"].value * data["graphite_heat_capacity"].value,
        )

    def _inlet(self, inputs) -> float:
        if "inlet_temperature" in inputs:
            return float(inputs["inlet_temperature"].values[0])
        return self.inlet

    def _unheated(self, old, inputs, flow, dt):
        """Salt and graphite temperature as they would be without any heat: the same
        balances and the same backward Euler step as the thermal module."""
        stream, h = 2 * self.capacity_rate * flow, self.conductance
        salt_store, graphite_store = (c / dt for c in self.capacities)
        a, d = salt_store + h + stream, graphite_store + h
        b = salt_store * old[0] + stream * self._inlet(inputs)
        e = graphite_store * old[1]
        salt = (b * d + h * e) / (a * d - h * h)
        return np.array([salt, (e + h * salt) / d])

    def _temperature_feedback(self, inputs, unheated):
        """Coefficient times the change from the design inlet temperature. The rise made by
        heat, above the `unheated` temperature, counts with its weight: salt and graphite are
        hottest where the flux is highest. A front of colder or hotter salt is not weighted."""
        total = 0.0
        for name, coefficient, weight, without in (
            ("fuel_temperature", self.fuel_coefficient, self.fuel_weight, unheated[0]),
            ("graphite_temperature", self.graphite_coefficient, self.graphite_weight, unheated[1]),
        ):
            size = inputs[name].values.size
            if size != 1:
                raise ValueError(f"{name}: point_kinetics_drift needs one value, got {size}")
            values = inputs[name].values
            total = total + coefficient * (values - self.inlet + (weight - 1) * (values - without))
        return total

    def solve_steady(self, inputs):
        source = self.fractions / self.generation_time * self.power
        precursors = source / _removal(self.decay, self.core_time, self.loop_time)
        unheated = np.full(2, self._inlet(inputs))
        feedback = self._temperature_feedback(inputs, unheated)
        if "xenon_reactivity" in inputs:
            feedback = feedback + inputs["xenon_reactivity"].values
        loss = circulation_loss(self.fractions, self.decay, self.core_time, self.loop_time)
        fields = {
            "power": Field("power", [self.power], self.mesh),
            "reactivity": Field("reactivity", loss - feedback, self.mesh),
        }
        state = {
            "power": np.array([self.power]),
            "unheated": unheated,
            "precursors": precursors,
            "external_reactivity": fields["reactivity"].values,
            # precursors in the core at earlier times, needed when they return from the loop
            "history_age": np.zeros(1),
            "history": precursors[np.newaxis],
            # seconds of full flow since then; differs from the age when the pump slows
            "history_travel": np.zeros(1),
        }
        return state, fields

    def advance(self, state, inputs, dt):
        """One backward Euler step.

        `inserted_reactivity`, `xenon_reactivity` and `flow_fraction` (of the full pump
        flow, 0 to 1) are optional.

        The output `reactivity` stays the external reactivity, now as imposed.
        """
        if not 0 < dt <= self.loop_time:
            raise ValueError(f"time step must be in (0, {self.loop_time}] s, got {dt}")
        external = state["external_reactivity"]
        inserted = inputs.get("inserted_reactivity")
        if inserted is not None:
            external = external + inserted.values
        flow = float(inputs["flow_fraction"].values[0]) if "flow_fraction" in inputs else 1.0
        if not 0 <= flow <= 1:
            raise ValueError(f"flow fraction must be in [0, 1], got {flow}")
        unheated = self._unheated(state["unheated"], inputs, flow, dt)
        total = external + self._temperature_feedback(inputs, unheated)
        if "xenon_reactivity" in inputs:
            total = total + inputs["xenon_reactivity"].values
        outflow = flow / self.core_time
        age = state["history_age"] + dt
        travel, history = state["history_travel"] + dt * flow, state["history"]
        # what left the core one loop volume ago, and how long ago that was
        if self.loop_time > travel[0]:
            left, waited = history[0], age[0] + self.loop_time - travel[0]
        else:
            left = np.array([np.interp(-self.loop_time, -travel, c) for c in history.T])
            waited = np.interp(-self.loop_time, -travel, age)
        returning = left * np.exp(-self.decay * waited) * outflow
        old = state["precursors"] + dt * returning
        loss_rate = 1 + dt * (self.decay + outflow)
        source = dt * self.fractions / self.generation_time
        denominator = (
            1
            - dt * (total - self.fractions.sum()) / self.generation_time
            - dt * np.sum(self.decay * source / loss_rate)
        )
        if denominator[0] <= 0:
            raise ValueError(f"time step {dt} s is too long for a reactivity of {total[0]:.3g}")
        power = (state["power"] + dt * np.sum(self.decay * old / loss_rate)) / denominator
        precursors = (old + source * power) / loss_rate

        # while the pump stands still only the oldest and newest sample at that point matter
        if len(travel) > 1 and travel[-1] == travel[-2] == 0.0:
            age, travel, history = age[:-1], travel[:-1], history[:-1]
        age, travel = np.append(age, 0.0), np.append(travel, 0.0)
        history = np.vstack([history, precursors])
        # keep one sample beyond the loop volume; an unchanged full-flow history needs only one
        first = max(np.count_nonzero(travel >= self.loop_time) - 1, 0)
        unchanged = np.allclose(history[first:], precursors, rtol=1e-12, atol=0.0)
        if unchanged and np.allclose(age[first:], travel[first:], rtol=1e-12, atol=0.0):
            first = len(age) - 1
        new = {
            "power": power,
            "unheated": unheated,
            "precursors": precursors,
            "external_reactivity": state["external_reactivity"],
            "history_age": age[first:],
            "history": history[first:],
            "history_travel": travel[first:],
        }
        mesh = self.mesh
        return new, {
            "power": Field("power", power, mesh),
            "reactivity": Field("reactivity", external, mesh),
        }


register("neutronics", "point_kinetics_drift", PointKineticsDrift)
