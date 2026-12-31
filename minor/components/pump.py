"""A centrifugal pump: head against speed and flow, and how it runs down without its motor."""

import math
import tomllib
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from minor.data.reactor import check_source

FLAT = (1.0, 0.0, 0.0)  # head follows the speed squared and not the flow


@dataclass(frozen=True)
class Pump:
    """Speed, flow and head are shares of the design point.

    head = a s^2 + b s q + c q|q|: the similarity laws hold for any a, b, c. `c` is also what the
    pump at rest takes from a flow, in both directions; no measurement stands behind that use.

    Without its motor ds/dt = -(s^2 + friction) / coast_time: the torque of the salt follows the
    speed squared, that of bearings and seals is constant.
    """

    shape: tuple[float, float, float] = FLAT
    coast_time: float = 10.0  # s
    friction: float = 0.0

    def __post_init__(self):
        if not 0 < self.coast_time < math.inf:
            raise ValueError(f"coast_time must be finite and > 0 s, got {self.coast_time}")
        if not 0 <= self.friction < math.inf:
            raise ValueError(f"friction must be finite and >= 0, got {self.friction}")
        if self.shape[2] > 0:
            raise ValueError(f"a pump at rest must resist: c must be <= 0, got {self.shape[2]}")

    def head(self, speed: float, flow: float) -> float:
        a, b, c = self.shape
        return a * speed**2 + b * speed * flow + c * flow * abs(flow)

    @property
    def stops_after(self) -> float:
        """Seconds from full speed to rest."""
        if self.friction == 0:
            return math.inf
        root = math.sqrt(self.friction)
        return self.coast_time / root * math.atan(1 / root)

    def coast(self, speed: float, dt: float) -> float:
        """Speed after `dt` without the motor."""
        if self.friction == 0:
            return speed / (1 + speed * dt / self.coast_time)
        root = math.sqrt(self.friction)
        angle = math.atan(speed / root) - root * dt / self.coast_time
        return root * math.tan(angle) if angle > 0 else 0.0


def load_pump(name: str, **options) -> tuple[Pump, list[tuple[float, float, float]]]:
    """Pump with the parabola closest to the measured points, and those points as shares of the
    design point (speed, flow, head). `options` go to `Pump`."""
    text = (files("minor.data") / "pumps" / f"{name}.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    check_source(data, data["sources"], name)
    design = data["design"]
    points = np.array(data["measured"]["points"]) / [design[k] for k in ("speed", "flow", "head")]
    s, q, h = points.T
    # in the form of the similarity laws, so each speed counts alike
    terms = np.stack([np.ones_like(s), q / s, (q / s) ** 2], axis=1)
    shape = np.linalg.lstsq(terms, h / s**2, rcond=None)[0]
    return Pump(tuple(map(float, shape)), **options), [tuple(map(float, p)) for p in points]
