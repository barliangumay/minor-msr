"""Graphite in the vessel of the one-vessel layout: the gap at the wall when hot, what holds the graphite down, and
the way of the salt back to the lower plenum.

The metal grows about twice as much as the graphite. A gap that is there when both are cold is therefore wider when hot,
and the salt fills it. Graphite is lighter than fuel salt and has to be held down. Hand calculations of the concept
stage. Lengths in m, temperatures in K.

The layer of boron carbide on the reflector: how much of its boron-10 is used, the helium from that, and the delayed
neutrons born in the salt between the layer and the wall, which it cannot stop.
"""

import math
from dataclasses import dataclass

from minor.design.circuit import GRAVITY
from minor.thermal.friction import pipe as friction

ROOM = 294.0  # at which the parts are measured
# ORNL-4541, table S.1. The SI column of that table divides by 1.8 where it has to multiply; these come
# from its values per degree F: Hastelloy N 5.7e-6 at 80 F and 9.5e-6 at 1300 F, graphite 2.3e-6.
METAL_COLD, METAL_HOT, METAL_TEMPERATURES = 5.7e-6 * 1.8, 9.5e-6 * 1.8, (300.0, 978.0)
GRAPHITE = 2.3e-6 * 1.8


def metal_growth(temperature: float, mean: bool = False) -> float:
    """Growth of Hastelloy N from room temperature, m/m.

    The report does not say whether its coefficient is that at the temperature or the mean from room temperature on.
    The first gives less growth and is used; `mean` takes the second.
    """
    def coefficient(t):
        low, high = METAL_TEMPERATURES
        return METAL_COLD + (METAL_HOT - METAL_COLD) * (t - low) / (high - low)
    return (temperature - ROOM) * (coefficient(temperature) if mean else (coefficient(ROOM) + coefficient(temperature)) / 2)


def graphite_growth(temperature: float, table_3_4: bool = False) -> float:
    """m/m; `table_3_4` takes the other value of the report, 5.52e-6 + 1.0e-9 t per K with t in C, as a mean."""
    return (temperature - ROOM) * (5.52e-6 + 1.0e-9 * (temperature - 273.15) if table_3_4 else GRAPHITE)


def widening(size: float, temperature: float, **which) -> float:
    """How much more a metal part of this size grows than graphite of the same size."""
    return size * (metal_growth(temperature, which.get("mean", False)) - graphite_growth(temperature, which.get("table_3_4", False)))


@dataclass(frozen=True)
class Annulus:
    """Ring between reflector and vessel, `radius` at its inside."""

    radius: float
    gap: float
    height: float

    @property
    def area(self) -> float:
        return math.pi * ((self.radius + self.gap) ** 2 - self.radius**2)

    @property
    def volume(self) -> float:
        return self.area * self.height

    def drop(self, salt, flow: float, temperature: float, heads: float) -> float:
        """Pa for `flow` kg/s going down; `heads` are the velocity heads of inlet and outlet."""
        mass, rho = flow / self.area, salt.density(temperature)
        reynolds = mass * 2 * self.gap / salt.viscosity(temperature)
        return (friction(reynolds) * self.height / 2 / self.gap + heads) * mass**2 / 2 / rho


def hold_down(graphite: float, density: float, rho: float, column: float, area: float, drag: float) -> dict[str, float]:
    """Force upwards, N, on a plate over the graphite with gas above it.

    `graphite` kg of `density`; `rho` of the salt; `column` m of salt over the plate in the riser; `area` of the plate;
    `drag` Pa lost in the core. The salt below the plate has the pressure of the column.
    """
    lift = graphite * (rho / density - 1) * GRAVITY
    return {"lift": lift, "drag": drag * area, "column": rho * GRAVITY * column * area,
            "together": lift + drag * area + rho * GRAVITY * column * area}


def plate_thickness(pressure: float, span: float, stress: float) -> float:
    """Of a clamped round panel with the radius `span`: the stress at its edge is 3/4 p a^2 / t^2."""
    return span * math.sqrt(0.75 * pressure / stress)


def shell_load(force: float, radius: float, wall: float, length: float, modulus: float) -> dict[str, float]:
    """Stress of a cylinder pressed along its axis, Pa, and that at which it buckles, with a fifth of the ideal value."""
    ideal = 0.605 * modulus * wall / radius
    column = math.pi**2 * modulus * radius**2 / 2 / length**2
    return {"stress": force / 2 / math.pi / radius / wall, "buckling": min(0.2 * ideal, column)}


def web_stress(force: float, radius: float, count: int, height: float, wall: float) -> float:
    """Bending stress, Pa, of upright webs along the radius that carry an even load on a disc out to its edge.

    Two opposite webs are one beam over the diameter, resting on the skirt. The load on it grows with the distance from
    the axis, so its moment in the middle is a sixth of the load times the radius.
    """
    return force / (count / 2) * radius / 6 / (wall * height**2 / 6)


def rib_stress(pressure: float, width: float, length: float, depth: float, wide: float) -> float:
    """Bending stress, Pa, of a rib fixed at both ends that carries `width` of a plate. The plate next to it is not counted."""
    return pressure * width * length**2 / 12 / (wide * depth**2 / 6)


AVOGADRO, BOLTZMANN = 6.02214e23, 1.380649e-23
B10_SHARE, B4C_MASS, B4C_FULL_DENSITY = 0.199, 55.25, 2.52  # atoms of natural boron, g/mol, g/cm3
ENERGY_A_FISSION, NEUTRONS_A_FISSION = 3.2e-11, 2.43  # J, uranium-235


def boron_use(flux: float, seconds: float, layer: float, filled: float, temperature: float) -> dict[str, tuple[float, float]]:
    """Boron-10 used in a layer that absorbs every thermal neutron reaching it, as (low, high).

    `flux` per cm2 and s is that at the place without the layer. In an isotropic flux a quarter of it crosses a surface
    from one side; a half is the most that a black layer draws. Each capture makes one atom of helium. `pressure`, Pa,
    is what the helium would have if all of it left the grains and stayed in the pores, `filled` being the solid share.
    """
    there = 4 * B10_SHARE * filled * B4C_FULL_DENSITY / B4C_MASS * AVOGADRO * 100 * layer  # per cm2
    captured = tuple(share * flux * seconds for share in (0.25, 0.5))
    pores = (1 - filled) * 100 * layer  # cm3 per cm2
    return {"captures_per_cm2": captured, "share_used": tuple(c / there for c in captured),
            "pressure": tuple(1e6 * c / pores * BOLTZMANN * temperature for c in captured)}


def delayed_flux(power: float, fraction: float, share: float, area: float) -> float:
    """Flux, per cm2 and s, on a wall from the delayed neutrons born in a thin ring of salt beside it.

    `share` of all salt is in the ring; the precursors are taken as spread evenly over the salt, which is too much for
    those that decay within seconds. Half of the neutrons go to the wall, with a mean cosine of a half; none scatter
    back. `area` of the wall in m2, `power` in W.
    """
    born = power / ENERGY_A_FISSION * NEUTRONS_A_FISSION * fraction * share
    return born / 2 / (1e4 * area) / 0.5
