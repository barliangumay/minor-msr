"""Heat, pressure and salt balance of the primary circuit: core, pump, pipes, heat exchangers.

One heat exchanger and one pump in each loop; the loops are equal.
"""

import math
from dataclasses import dataclass

import numpy as np

from minor.data.salt import load_salt
from minor.design.exchanger import Exchanger, Stream, required_area
from minor.design.smr import load_limits
from minor.thermal.friction import pipe as friction

GRAVITY = 9.80665  # m/s^2


@dataclass(frozen=True)
class Pipe:
    diameter: float  # m, inside
    length: float  # m, of one loop
    bends: int

    def __post_init__(self):
        if not (0 < self.diameter < math.inf and 0 < self.length < math.inf and self.bends >= 0):
            raise ValueError(f"a pipe needs diameter and length > 0 and bends >= 0, got {self}")

    @property
    def area(self) -> float:
        return math.pi / 4 * self.diameter**2


@dataclass(frozen=True)
class Circuit:
    loops: int
    exchanger: Exchanger  # of one loop, fuel in the tubes
    pipe: Pipe
    coolant: str  # name of a salt
    coolant_cold: float  # K
    coolant_hot: float

    def __post_init__(self):
        if self.loops < 1:
            raise ValueError(f"loops must be at least 1, got {self.loops}")


def pipe_drop(pipe: Pipe, salt, mass_flow: float, temperature: float, bend_loss: float = 0.3) -> float:
    """Pressure lost in the pipe, Pa."""
    speed_mass = mass_flow / pipe.area
    reynolds = speed_mass * pipe.diameter / salt.viscosity(temperature)
    heads = friction(reynolds) * pipe.length / pipe.diameter + bend_loss * pipe.bends
    return heads * speed_mass**2 / 2 / salt.density(temperature)


def fuel_flow(limits: dict) -> float:
    """Through the core, kg/s."""
    cold, hot = limits["inlet_temperature"], limits["outlet_temperature"]
    heat_capacity = load_salt("msre_fuel").heat_capacity((cold + hot) / 2)
    return limits["thermal_power"] / heat_capacity / (hot - cold)


def streams(circuit: Circuit, limits: dict) -> tuple[Stream, Stream]:
    """Fuel and coolant of one loop."""
    fuel = Stream(load_salt("msre_fuel"), fuel_flow(limits) / circuit.loops,
                  limits["outlet_temperature"], limits["inlet_temperature"])
    coolant = load_salt(circuit.coolant)
    middle = (circuit.coolant_cold + circuit.coolant_hot) / 2
    flow = limits["thermal_power"] / circuit.loops / coolant.heat_capacity(middle) / (
        circuit.coolant_hot - circuit.coolant_cold)
    return fuel, Stream(coolant, flow, circuit.coolant_cold, circuit.coolant_hot)


def _core_drop(core: dict, limits: dict) -> float:
    """Of the mean fuel channel. The orifices that spread the flow come in D2."""
    salt = load_salt("msre_fuel")
    middle = (limits["inlet_temperature"] + limits["outlet_temperature"]) / 2
    height = core["diameter"] / 100
    channel = 2 * core["pitch"] / 100 * math.sqrt(core["salt_fraction"] / math.pi)
    speed_mass = fuel_flow(limits) / (math.pi / 4 * height**2 * core["salt_fraction"])
    factor = friction(speed_mass * channel / salt.viscosity(middle))
    return factor * height / channel * speed_mass**2 / 2 / salt.density(middle)


def balance(circuit: Circuit, core: dict, limits: dict | None = None) -> dict:
    """Temperatures (K), flows (kg/s), pressure drops (Pa), pump, salt outside the core (m^3)
    and area of one exchanger (m^2): built, and needed when clean. The heat is given, so an exchanger
    that is too small shows only there."""
    limits = limits or load_limits()
    fuel, coolant = streams(circuit, limits)
    salt, hot, cold = fuel.salt, fuel.inlet, fuel.outlet
    # with the tube length as built; fouling changes the area needed and not the drops
    found = required_area(circuit.exchanger, fuel, coolant)
    # half of the pipe is hot, half cold
    pipes = np.mean([pipe_drop(circuit.pipe, salt, fuel.mass_flow, t, limits["bend_loss"])
                     for t in (hot, cold)])
    drops = {
        "core": _core_drop(core, limits),
        "vessel": limits["vessel_head"] * GRAVITY * salt.density(cold),
        "pipes": float(pipes),
        "exchanger": found["tube_drop"],
    }
    pressure = sum(drops.values())
    density = salt.density(hot)  # the pump stands in the hot leg
    volume_flow = fuel.mass_flow / density
    tubes = circuit.loops * circuit.exchanger.tube_volume
    volumes = {
        "tubes": tubes,
        "exchanger_heads": limits["exchanger_head_share"] * tubes,
        "pipes": circuit.loops * circuit.pipe.area * circuit.pipe.length,
        "pump_bowls": limits["pump_bowl_time"] * circuit.loops * volume_flow,
    }
    volumes["total"] = sum(volumes.values())
    power = limits["thermal_power"]
    return {
        "temperatures": {"fuel_hot": hot, "fuel_cold": cold,
                         "coolant_hot": coolant.outlet, "coolant_cold": coolant.inlet},
        "flows": {"core": fuel.mass_flow * circuit.loops, "loop": fuel.mass_flow,
                  "coolant": coolant.mass_flow * circuit.loops},
        "drops": drops,
        "coolant_drop": found["shell_drop"],
        "pump_head": pressure / density / GRAVITY,
        "pump_power": circuit.loops * volume_flow * pressure / limits["pump_efficiency"],
        "pipe_speed": volume_flow / circuit.pipe.area,
        "salt_volume": volumes,
        "area": {"built": circuit.exchanger.area, "needed_clean": found["area"]},
        "energy_error": max(abs(-circuit.loops * fuel.heat / power - 1),
                            abs(circuit.loops * coolant.heat / power - 1)),
    }
