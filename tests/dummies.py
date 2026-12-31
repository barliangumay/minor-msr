"""Dummy modules without real physics, for testing the contract and the registry."""

import numpy as np

from minor.core.fields import Field, Mesh

MESH = Mesh("core", np.array([1.0]))


class ConstantPower:
    inputs: frozenset[str] = frozenset()
    outputs = frozenset({"power"})

    def __init__(self, level: float):
        self.level = level

    def _power(self) -> float:
        return self.level

    def solve_steady(self, inputs):
        return {}, {"power": Field("power", np.array([self._power()]), MESH)}

    def advance(self, state, inputs, dt):
        return dict(state), self.solve_steady(inputs)[1]


class ConstantPowerDensity(ConstantPower):
    VOLUME = 2.0  # m^3

    def _power(self):
        return self.level * self.VOLUME


class HeatedSalt:
    inputs = frozenset({"power"})
    outputs = frozenset({"fuel_temperature"})
    TAU = 10.0  # s

    def __init__(self, resistance: float):
        self.resistance = resistance

    def _target(self, inputs):
        return 900.0 + self.resistance * inputs["power"].values

    def _fields(self, temperature):
        return {"fuel_temperature": Field("fuel_temperature", temperature, MESH)}

    def solve_steady(self, inputs):
        temperature = self._target(inputs)
        return {"T": temperature}, self._fields(temperature)

    def advance(self, state, inputs, dt):
        target = self._target(inputs)
        temperature = target + (state["T"] - target) * np.exp(-dt / self.TAU)
        return {"T": temperature}, self._fields(temperature)
