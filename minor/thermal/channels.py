"""One-dimensional channels in parallel between two plenums: all have the same pressure drop.

A bypass is one more channel. Friction is 64 / Re in laminar and the Blasius law in turbulent
flow, whichever is larger (they cross at Re = 1187), so the drop grows steadily with the flow.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Channel:
    count: float  # identical channels taken together
    area: float  # m^2, of one
    diameter: float  # m, hydraulic
    length: float  # m
    loss: float = 0.0  # form loss coefficient of inlet and outlet

    def pressure_drop(self, flow: float, density: float, viscosity: float) -> float:
        """Pa, for the volume flow (m^3/s) of all `count` channels."""
        if not flow >= 0:
            raise ValueError(f"flow must be >= 0 m^3/s, got {flow}")
        velocity = flow / (self.count * self.area)
        reynolds = density * velocity * self.diameter / viscosity
        if reynolds <= 0:
            return 0.0
        friction = max(64 / reynolds, 0.3164 / reynolds**0.25)
        return (friction * self.length / self.diameter + self.loss) * density * velocity**2 / 2


def split_flow(total: float, channels, density: float, viscosity):
    """Volume flow of every channel group and the common pressure drop (Pa).

    `viscosity` (Pa s) has one value per group, so a hot channel can take more.
    """
    if not (np.isfinite(total) and total > 0):
        raise ValueError(f"total flow must be > 0 m^3/s, got {total}")

    def flow_of(channel, mu, drop):
        if channel.pressure_drop(2 * total, density, mu) <= drop:
            return 2 * total
        return brentq(
            lambda q: channel.pressure_drop(q, density, mu) - drop, 0.0, 2 * total,
            xtol=1e-15, rtol=1e-13,
        )

    def flows(drop):
        return np.array([flow_of(*pair, drop) for pair in zip(channels, viscosity, strict=True)])

    # at the drop that the whole flow causes in any one channel, together they carry at least it
    top = max(c.pressure_drop(total, density, mu) for c, mu in zip(channels, viscosity, strict=True))
    drop = brentq(lambda p: flows(p).sum() - total, 0.0, top, rtol=1e-13)
    return flows(drop), float(drop)
