"""Cooler of the closed cooling circuit: plates part the gas of the circuit from outside air.

The gas that has been near the reactor stays inside the containment and goes round by itself: it
rises hot, falls through the cooler and returns cold. Outside air rises between the other plates
to a stack. Only heat passes the plates. Units: m, kg, s, K, W.
"""

import math
from dataclasses import dataclass

GRAVITY, PRESSURE, PRANDTL = 9.80665, 101325.0, 0.7


@dataclass(frozen=True)
class Gas:
    constant: float  # J/(kg K)
    heat_capacity: float  # J/(kg K), taken as constant
    viscosity: float  # at 273 K, Pa s
    conductivity: float  # at 300 K, W/(m K)

    def density(self, temperature: float) -> float:
        return PRESSURE / self.constant / temperature

    def mu(self, temperature: float) -> float:
        return self.viscosity * (temperature / 273.15) ** 0.7

    def k(self, temperature: float) -> float:
        return self.conductivity * (temperature / 300) ** 0.8


AIR = Gas(287.05, 1010.0, 1.716e-5, 0.0262)
NITROGEN = Gas(296.8, 1041.0, 1.663e-5, 0.0259)


@dataclass(frozen=True)
class Cooler:
    """All coolers together. Gas falls and air rises between flat plates, laminar in both."""

    channels: int  # for the gas, and as many for the air
    gap: float
    width: float
    length: float  # in the direction of the flow
    inlet: float  # K, outside air
    stack: float  # hot air over the middle of the plates
    loss: float  # velocity heads of louvres, bends and stack, on the speed in the stack
    stack_area: float
    gas: Gas = NITROGEN

    @property
    def flow_area(self) -> float:
        """Of one side."""
        return self.channels * self.gap * self.width

    @property
    def area(self) -> float:
        return 2 * self.channels * self.width * self.length

    def resistance(self, gas: Gas, temperature: float) -> float:
        """Pressure drop over mass flow, Pa s/kg, for laminar flow between plates (f = 96/Re)."""
        return 12 * gas.mu(temperature) * self.length / self.gap**2 / gas.density(temperature) / self.flow_area

    def reynolds(self, gas: Gas, flow: float, temperature: float) -> float:
        return flow / self.flow_area * 2 * self.gap / gas.mu(temperature)

    def _air_flow(self, out: float) -> float:
        """kg/s of outside air that the stack draws when it leaves the plates at `out` K."""
        drive = GRAVITY * self.stack * (AIR.density(self.inlet) - AIR.density(out))
        square = self.loss / 2 / AIR.density(out) / self.stack_area**2
        line = self.resistance(AIR, (self.inlet + out) / 2)
        return (-line + math.sqrt(line**2 + 4 * square * drive)) / 2 / square

    def cool(self, hot: float, flow: float) -> dict[str, float]:
        """State with `flow` kg/s of gas that comes in at `hot` K."""
        low, high = self.inlet + 1e-3, hot
        gas_rate = flow * self.gas.heat_capacity
        for _ in range(30):
            out = (low + high) / 2
            air = self._air_flow(out)
            air_rate = air * AIR.heat_capacity
            # one wall between two laminar flows, each with Nu = 7.54 on twice the gap
            films = [7.54 * g.k((self.inlet + hot) / 2) / (2 * self.gap) for g in (self.gas, AIR)]
            units = self.area / (1 / films[0] + 1 / films[1]) / min(gas_rate, air_rate)
            ratio = min(gas_rate, air_rate) / max(gas_rate, air_rate)
            fall = math.exp(-units * (1 - ratio))
            share = units / (1 + units) if ratio > 0.9999 else (1 - fall) / (1 - ratio * fall)
            heat = share * min(gas_rate, air_rate) * (hot - self.inlet)
            low, high = (out, high) if heat > air_rate * (out - self.inlet) else (low, out)
        return {"heat": heat, "gas_outlet": hot - heat / gas_rate, "air_outlet": out, "air_flow": air}
