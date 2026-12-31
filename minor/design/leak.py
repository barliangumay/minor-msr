"""Coolant salt that leaks into the fuel: pressures on both sides of the coils, flow through a broken tube, BF3.

Sodium fluoroborate splits into NaF and BF3. In fuel salt the BF3 follows Henry's law; what the salt does not hold
at the pressure of the cover gas leaves as gas.
"""

import math

from minor.components.network import GRAVITY
from minor.thermal.friction import pipe as pipe_friction

GAS = 8.314  # J/(mol K)
ATMOSPHERE = 101325.0
# mol of BF3 in a litre of fuel salt at 1 atm, by K. Shaffer, Grimes, Watson, Nucl. Sci. Eng. 12 (1962) 337, abstract
HENRY = {773.15: 0.265, 823.15: 0.145, 873.15: 0.0846, 973.15: 0.0351}
BORATE = 0.92  # mol of NaBF4 per mol of coolant
COOLANT_MOLE = BORATE * 0.109794 + (1 - BORATE) * 0.041988  # kg
BORON = 0.01081  # kg/mol


def borate(mass: float) -> float:
    """mol of NaBF4, so of boron, in `mass` kg of coolant."""
    return BORATE * mass / COOLANT_MOLE


def henry(temperature: float) -> float:
    """mol/(m^3 Pa): a line through ln H over 1/T, fitted to the four measured values."""
    x = [1 / t for t in HENRY]
    y = [math.log(h * 1000 / ATMOSPHERE) for h in HENRY.values()]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sum((a - mx) ** 2 for a in x)
    return math.exp(my + slope * (1 / temperature - mx))


def bf3_pressure(moles: float, volume: float, temperature: float) -> float:
    """Pa over fuel salt that holds all of the `moles`."""
    return moles / volume / henry(temperature)


def fuel_pressures(gas: float, surface: float, high: float, low: float, density: float, head: float, tube_drop: float) -> tuple[float, float]:
    """Pa over the atmosphere at the top and the foot of the coils. `gas`: over the salt in the pump bowls at height
    `surface`; `head`: Pa of the running pumps, 0 when they stand (then `tube_drop` is 0 as well)."""
    top = gas + density * GRAVITY * (surface - high) + head
    return top, top + density * GRAVITY * (high - low) - tube_drop


def coolant_pressures(outlet: float, high: float, low: float, density: float, shell_drop: float) -> tuple[float, float]:
    """The same for the coolant, which rises outside the tubes; `outlet` at the top is set by the expansion tank."""
    return outlet, outlet + density * GRAVITY * (high - low) + shell_drop


def through_tube(excess: float, bore: float, length: float, density: float, viscosity: float, heads: float = 1.5) -> float:
    """kg/s of coolant through one open end of a tube that is `length` long, at `excess` Pa."""
    if excess <= 0:
        return 0.0
    area, flow = math.pi / 4 * bore**2, 0.0
    speed = math.sqrt(2 * excess / density / heads)
    for _ in range(60):
        loss = heads + pipe_friction(max(density * speed * bore / viscosity, 10.0)) * length / bore
        speed = 0.5 * (speed + math.sqrt(2 * excess / density / loss))
        flow = density * speed * area
    return flow


def purge_time(volume: float, temperature: float, gas_flow: float) -> float:
    """s in which helium lowers the BF3 in the salt by a factor e. `gas_flow` in m^3/s at the temperature of the
    salt; the gas leaves with the pressure of BF3 that belongs to the salt."""
    return volume * henry(temperature) * GAS * temperature / gas_flow
