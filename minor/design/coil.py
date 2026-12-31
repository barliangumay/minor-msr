"""Exchanger module with helical tubes: long tubes in a short vessel, and they drain by gravity.

Fuel runs down inside the tubes, the coolant up across them. Laws of heat transfer as in
`exchanger`: a straight tube inside, which leaves out the gain of a coil, and an ideal bank
outside with its leakage factor. The friction in the tubes is that of a coil (Mishra and Gupta,
1979). No measurement of a salt coil has been compared with this.
"""

import math
from dataclasses import dataclass

from minor.design.exchanger import LEAKAGE_HEAT, PIECES, TUBE_ENDS, Stream, _log_mean
from minor.thermal.friction import tube_bank
from minor.thermal.heat_transfer import bank_colburn, tube_nusselt, wall_resistance


@dataclass(frozen=True)
class Coil:
    tubes: int
    outer: float  # of a tube, m
    wall: float
    length: float  # of a tube
    columns: int
    first: float  # mean diameter of the innermost coil
    across: float  # radial pitch
    along: float  # vertical pitch
    wall_conductivity: float

    def __post_init__(self):
        if self.tubes < 1 or self.columns < 1:
            raise ValueError("a coil needs at least one tube and one column")
        if not 0 < 2 * self.wall < self.outer < min(self.across, self.along):
            raise ValueError(f"tube {self.outer}, wall {self.wall} and pitches do not fit")
        if not self.first > 10 * self.outer:
            raise ValueError(f"innermost coil {self.first} is bent tighter than 10 tube diameters")
        if not 0 < self.length < math.inf:
            raise ValueError(f"length must be finite and > 0, got {self.length}")

    @property
    def inner(self) -> float:
        return self.outer - 2 * self.wall

    @property
    def diameters(self) -> list[float]:
        return [self.first + 2 * i * self.across for i in range(self.columns)]

    @property
    def mean_diameter(self) -> float:
        return sum(self.diameters) / self.columns

    @property
    def shell(self) -> float:
        """Inside diameter of the shroud, half a pitch off the last coil."""
        return self.diameters[-1] + self.across

    @property
    def height(self) -> float:
        """Every coil is filled over the same height; the tubes share the columns."""
        return self.tubes * self.length * self.along / (math.pi * sum(self.diameters))

    @property
    def area(self) -> float:
        return math.pi * self.outer * self.length * self.tubes

    @property
    def tube_volume(self) -> float:
        return math.pi / 4 * self.inner**2 * self.length * self.tubes

    @property
    def free_area(self) -> float:
        """For the coolant, between the coils, m^2."""
        return math.pi * sum(self.diameters) * (self.across - self.outer)


def coil_friction(reynolds: float, ratio: float) -> float:
    """Darcy factor; `ratio` is the bore over the diameter of the coil."""
    critical = 2100 * (1 + 12 * math.sqrt(ratio))
    dean = max(reynolds * math.sqrt(ratio), 1.0)
    laminar = 64 / reynolds * (1 + 0.033 * math.log10(dean) ** 4)
    turbulent = 0.3164 / reynolds**0.25 + 0.03 * math.sqrt(ratio)
    return laminar if reynolds < critical else max(laminar, turbulent)


def tube_drop(coil: Coil, salt, mass_flow: float, temperature: float) -> float:
    """Pressure lost by the fuel in the tubes of one module, Pa."""
    speed_mass = mass_flow / (coil.tubes * math.pi / 4 * coil.inner**2)
    factor = coil_friction(speed_mass * coil.inner / salt.viscosity(temperature),
                           coil.inner / coil.mean_diameter)
    return (factor * coil.length / coil.inner + TUBE_ENDS) * speed_mass**2 / 2 / salt.density(temperature)


def coil_duty(coil: Coil, fuel: Stream, coolant: Stream) -> dict[str, float]:
    """Area the duty needs when clean, coefficients, and pressure drops with the length as built."""
    given, taken = fuel.heat, coolant.heat
    if not (given < 0 < taken and math.isclose(given, -taken, rel_tol=1e-6)):
        raise ValueError(f"the streams must exchange the same heat, got {given} and {taken} W")
    if not (fuel.inlet > coolant.outlet and fuel.outlet > coolant.inlet):
        raise ValueError("the temperatures of the streams cross")
    inside_mass = fuel.mass_flow / (coil.tubes * math.pi / 4 * coil.inner**2)
    outside_mass = coolant.mass_flow / coil.free_area
    ratio = coil.across / coil.outer
    solid = wall_resistance(coil.outer, coil.inner, coil.wall_conductivity)
    area = fuel_drop = coolant_drop = 0.0
    least = math.inf
    for i in range(PIECES):
        ends = [(fuel.inlet + x * (fuel.outlet - fuel.inlet),
                 coolant.outlet + x * (coolant.inlet - coolant.outlet))
                for x in (i / PIECES, (i + 1) / PIECES)]
        hot, cold = ((a + b) / 2 for a, b in zip(*ends, strict=True))
        difference = _log_mean(*(a - b for a, b in ends))

        salt = fuel.salt
        mu, cp, k = salt.viscosity(hot), salt.heat_capacity(hot), salt.conductivity(hot)
        reynolds = inside_mass * coil.inner / mu
        least = min(least, reynolds)
        inside = tube_nusselt(reynolds, mu * cp / k) * k / coil.inner
        gradient = coil_friction(reynolds, coil.inner / coil.mean_diameter) / coil.inner * (
            inside_mass**2 / 2 / salt.density(hot))

        salt = coolant.salt
        mu, cp, k = salt.viscosity(cold), salt.heat_capacity(cold), salt.conductivity(cold)
        reynolds = outside_mass * coil.outer / mu
        outside = LEAKAGE_HEAT * bank_colburn(reynolds, ratio) * cp * outside_mass / (mu * cp / k) ** (2 / 3)
        row = 2 * tube_bank(reynolds, ratio) * outside_mass**2 / salt.density(cold)

        piece = -given / PIECES / difference * (coil.outer / coil.inner / inside + solid + 1 / outside)
        area += piece
        fuel_drop += piece * gradient
        coolant_drop += piece * row
    middle = fuel.salt.density((fuel.inlet + fuel.outlet) / 2)
    lmtd = _log_mean(fuel.inlet - coolant.outlet, fuel.outlet - coolant.inlet)
    return {
        "area": area, "overall": -given / area / lmtd, "least_reynolds": least,
        "tube_drop": fuel_drop / area * coil.length + TUBE_ENDS * inside_mass**2 / 2 / middle,
        "shell_drop": coolant_drop / area * coil.height / coil.along,
    }
