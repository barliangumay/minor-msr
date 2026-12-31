"""Tritium in the closed cooling gas: a side stream catches it, the plates of the coolers and leaks let some out.

The gas is well mixed. Tritium crosses steel by the root of its pressure (Sieverts), without the slower steps at the surface
and without oxide, so what passes the plates is an upper bound. Hydrogen in the gas competes for the same places. Units: mol, m, s, K, Pa.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from minor.design.tritium import ATOMS_PER_CURIE, DAY

AVOGADRO, GAS = 6.02214e23, 8.31446
CURIE = ATOMS_PER_CURIE / 2 / AVOGADRO  # mol of T2


def steel_permeability(temperature):
    """mol/(m s Pa^(1/2)) of hydrogen through austenitic steel, San Marchi and others (SAND2005-7659C); taken for tritium too."""
    return 1.2e-7 * np.exp(-59800.0 / GAS / temperature)


@dataclass(frozen=True)
class GasLoop:
    made: float  # Ci a day that come into the gas
    volume: float  # m3 of gas
    warm: float  # K, mean of the gas in it
    area: float  # of the plates
    plate: float  # thickness
    hot: float  # K, plate where the gas comes in
    cold: float  # K, plate where it leaves
    stream: float  # m3/s through the catcher, at `cold`
    caught: float  # share in one pass
    leak: float  # share of the gas a day
    hydrogen: float = 0.0  # mol per mol of gas, kept up on purpose
    pressure: float = 101325.0

    @property
    def moles(self) -> float:
        return self.pressure * self.volume / GAS / self.warm

    @property
    def conductance(self) -> float:
        """mol/(s Pa^(1/2)) of all plates; their temperature falls evenly from hot to cold."""
        along = np.linspace(self.hot, self.cold, 401)
        return float(np.trapezoid(steel_permeability(along), dx=1 / 400)) * self.area / self.plate

    def flows(self, share: float) -> dict[str, float]:
        """Ci a day out of the gas when `share` of its molecules are T2."""
        side = self.pressure * self.stream / GAS / self.cold
        plates = self.conductance * math.sqrt(self.pressure) * share / math.sqrt(share + self.hydrogen) if share > 0 else 0.0
        return {k: v * DAY / CURIE for k, v in
                {"caught": side * self.caught * share, "plates": plates, "leaks": self.leak / DAY * self.moles * share}.items()}

    def steady(self) -> dict[str, float]:
        low, high = 0.0, 1.0
        for _ in range(200):
            share = (low + high) / 2
            low, high = (low, share) if sum(self.flows(share).values()) > self.made else (share, high)
        return self.flows(share) | {"share": share, "held": share * self.moles / CURIE}

    def stopped(self, time: float = DAY, steps: int = 2000) -> dict[str, float]:
        """Ci that leave in `time` s with the catcher stopped; hydrogen stays as it was."""
        still, share, out = replace(self, stream=0.0), self.steady()["share"], 0.0
        for _ in range(steps):
            gone = sum(still.flows(share).values()) * time / DAY / steps
            share += (self.made * time / DAY / steps - gone) * CURIE / self.moles
            out += gone
        return {"released": out, "held": share * self.moles / CURIE}
