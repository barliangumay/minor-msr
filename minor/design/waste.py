"""Canisters of discarded salt that stand in still air. Units: m, W, K."""

import math

from scipy.optimize import brentq

STEFAN = 5.670e-8


def canister(watts: float, wide: float, air: float, melts: float, conductivity: float = 1.0, emissivity: float = 0.7,
             cover: float = 0.0, cover_conductivity: float = 0.05) -> dict[str, float]:
    """Wall and middle of a long upright cylinder that makes `watts` per m^3 evenly.

    Natural convection of air on a tall wall, 1.31 dT^(1/3) W/(m^2 K), and radiation to surroundings at the temperature of the air.
    `conductivity` of the frozen salt is on the low side of the measured values of fluorides. Above `melts` the middle is only an upper limit.
    `cover`: thickness of insulation round it, mineral wool if nothing else is said; `wall` is then the edge of the salt.
    """
    flux = watts * wide**2 / 4 / (wide + 2 * cover)

    def given(wall: float) -> float:
        over = wall - air
        return 1.31 * over ** (4 / 3) + emissivity * STEFAN * (wall**4 - air**4)

    outside = brentq(lambda t: given(t) - flux, air, 3000.0)
    wall = outside + watts * wide**2 / 8 / cover_conductivity * math.log(1 + 2 * cover / wide)
    middle = wall + watts * wide**2 / 16 / conductivity
    return {"wall": wall, "middle": middle, "solid": middle < melts}
