"""How a control rod falls into its guide by its own weight."""

import math
from dataclasses import dataclass

from minor.thermal.friction import pipe

GRAVITY = 9.81


@dataclass(frozen=True)
class Rod:
    absorber: float  # radius, m
    skin: float  # thickness of the metal round it
    guide: float  # radius of the hole or tube it runs in
    length: float
    absorber_density: float = 2400.0
    skin_density: float = 8860.0

    def __post_init__(self):
        if not 0 < self.absorber < self.radius < self.guide:
            raise ValueError(f"absorber {self.absorber}, skin {self.skin} and guide {self.guide} do not fit")

    @property
    def radius(self) -> float:
        return self.absorber + self.skin

    @property
    def density(self) -> float:
        share = (self.absorber / self.radius) ** 2
        return share * self.absorber_density + (1 - share) * self.skin_density


def fall(rod: Rod, density: float, viscosity: float, entrance: float = 1.5, step: float = 1e-3, longest: float = 600.0,
         drag: float = 0.0) -> dict[str, float]:
    """Seconds until the rod has gone in by its length, and its highest speed.

    The fluid in the guide has to come up past the rod: its speed in the ring is that of the rod times rod area over ring
    area, and against the moving rod one more. The guide is closed below. `drag`: force of the drive, N.
    """
    area = math.pi * rod.radius**2
    ring = math.pi * (rod.guide**2 - rod.radius**2)
    wide = 2 * (rod.guide - rod.radius)
    mass = rod.density * area * rod.length
    depth = speed = time = fastest = 0.0
    while depth < rod.length:
        if time > longest:
            return {"time": math.inf, "speed": fastest}
        past = speed * (1 + area / ring)
        factor = pipe(max(density * past * wide / viscosity, 1.0)) if past > 0 else 0.0
        pressure = density * past**2 / 2 * (entrance + factor * depth / wide)
        force = (mass - density * area * depth) * GRAVITY - pressure * area - drag
        # the fluid that has to be moved counts as mass too
        heavy = mass + density * area * depth * area / ring
        speed = max(speed + force / heavy * step, 0.0)
        depth += speed * step
        time += step
        fastest = max(fastest, speed)
        if speed == 0.0 and force <= 0:
            return {"time": math.inf, "speed": fastest}
    return {"time": time, "speed": fastest}
