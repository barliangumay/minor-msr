"""Hall over the reactor: pressure after hot salt runs out, reinforcement, spread of what leaks. Units: m, kg, s, K, W, Pa."""

import math
from dataclasses import dataclass

STEFAN = 5.670e-8
AIR_R, AIR_CV = 287.0, 718.0  # J/(kg K)
ATMOSPHERE = 101325.0
GAS = 8.314  # J/(mol K)


@dataclass(frozen=True)
class Hall:
    radius: float
    height: float  # of the upright wall
    dome: float  # rise of the roof
    start: float = 313.15  # K of air and concrete
    lining: float = 0.006  # steel
    concrete_conductivity: float = 1.6
    concrete_capacity: float = 2.2e6  # J/(m^3 K)

    @property
    def floor(self) -> float:
        return math.pi * self.radius**2

    @property
    def volume(self) -> float:
        cap = math.pi * self.dome / 6 * (3 * self.radius**2 + self.dome**2)
        return self.floor * self.height + cap

    @property
    def walls(self) -> float:
        """Wall and roof."""
        return 2 * math.pi * self.radius * self.height + math.pi * (self.radius**2 + self.dome**2)


def _slab(temperature: list[float], flux: float, step: float, cell: float, conductivity: float, capacity: float) -> list[float]:
    """One explicit step of heat into a thick wall; `flux` W/m^2 into its first cell, the far side is insulated."""
    pass_on = [conductivity * (a - b) / cell for a, b in zip(temperature, temperature[1:], strict=False)] + [0.0]
    return [t + step / cell / capacity * ((pass_on[i - 1] if i else flux) - pass_on[i]) for i, t in enumerate(temperature)]


def spill(hall: Hall, mass: float, hot: float, liquidus: float, fusion: float, heat_capacity: float, conductivity: float, density: float,
          drops: float = 0.0, brick: float = 0.0, end: float = 86400.0, step: float = 1.0, vapour=None, vapour_of_drops: float = 0.0) -> dict[str, float]:
    """Salt lies on the floor at once, `drops` of it having given all heat down to the hall's temperature to the air.

    The pool is one temperature; a crust then slows what it gives upwards. It radiates to wall and roof, warms the
    air, and conducts into the floor, through `brick` m^2 K/W of insulation if there is any. Air is one temperature and gives heat to wall and roof.
    `vapour(T)`: Pa of a gas that the salt gives off, in rest over a surface of T. It passes the film of air like heat does (Lewis number 1), and none is
    taken back or lost. `vapour_of_drops`: mol of it from the drops, there at once.
    """
    air = ATMOSPHERE * hall.volume / AIR_R / hall.start
    pool, whole = mass * (1 - drops), mass * heat_capacity * hot + mass * fusion
    energy = pool * (heat_capacity * hot + fusion)  # over 0 K, liquid
    given = drops * mass * (heat_capacity * (hot - hall.start) + fusion)
    gas = hall.start + given / air / AIR_CV
    depth = mass / density / hall.floor
    cell = 0.01
    wall, floor = [hall.start] * 40, [hall.start] * 40
    best = {"peak_pressure": ATMOSPHERE * (gas / hall.start - 1), "gas_peak": gas, "wall_peak": hall.start, "floor_peak": hall.start, "peak_time": 0.0}
    t, taken, mol = 0.0, given, vapour_of_drops
    vapour_pressure = lambda: mol * GAS * gas / hall.volume  # noqa: E731
    best |= {"vapour_mol_after_an_hour": 0.0}
    if vapour:
        best["peak_pressure"] += vapour_pressure()
    while t < end:
        content = energy / pool
        solid = heat_capacity * liquidus
        salt = content / heat_capacity if content < solid else liquidus if content < solid + fusion else (content - fusion) / heat_capacity
        frozen = min(max((solid + fusion - content) / fusion, 0.0), 1.0)
        # half of the crust forms at the top, half at the floor
        cover = max(frozen * depth / 2, 1e-4) / conductivity
        # surface of the salt: what comes through the crust leaves by radiation and to the air
        low, high = gas if gas < salt else salt, max(salt, gas)
        for _ in range(30):
            top = (low + high) / 2
            film = 1.5 * abs(top - gas) ** (1 / 3)
            up = 0.8 * STEFAN * (top**4 - wall[0] ** 4) + film * (top - gas)
            low, high = (top, high) if (salt - top) / cover > up else (low, top)
        side = 1.5 * abs(gas - wall[0]) ** (1 / 3) * (gas - wall[0])
        down = (salt - floor[0]) / (cover + brick + cell / 2 / hall.concrete_conductivity)
        to_wall = 0.8 * STEFAN * (top**4 - wall[0] ** 4) * hall.floor / hall.walls + side
        energy -= step * hall.floor * (up + down)
        gas += step * (film * (top - gas) * hall.floor - side * hall.walls) / air / AIR_CV
        wall = _slab(wall, to_wall, step, cell, hall.concrete_conductivity, hall.concrete_capacity)
        floor = _slab(floor, down, step, cell, hall.concrete_conductivity, hall.concrete_capacity)
        taken += step * hall.floor * (up + down)
        t += step
        if vapour:
            middle = (top + gas) / 2
            wet = film * AIR_R * middle / ATMOSPHERE / (AIR_CV + AIR_R)  # m/s
            mol += step * hall.floor * wet * max(vapour(top) - vapour_pressure(), 0.0) / GAS / middle
            if t <= 3600:
                best["vapour_mol_after_an_hour"] = mol
        pressure = ATMOSPHERE * (gas / hall.start - 1) + vapour_pressure()
        if pressure > best["peak_pressure"]:
            best |= {"peak_pressure": pressure, "gas_peak": gas, "peak_time": t}
        best["wall_peak"], best["floor_peak"] = max(best["wall_peak"], wall[0]), max(best["floor_peak"], floor[0])
    stored = sum((x - hall.start) * cell * hall.concrete_capacity * a for w, a in ((wall, hall.walls), (floor, hall.floor)) for x in w) + air * AIR_CV * (gas - hall.start)
    return best | {"salt_end": salt, "gas_end": gas, "vapour_mol": mol, "balance": stored / taken, "of_salt_heat": taken / whole}


def boron_trifluoride(temperature: float) -> float:
    """Pa of BF3 over NaBF4-NaF 92-8 (ORNL-TM-3866: log10 of torr = 9.024 - 5920/T). Used for the frozen salt too, where it is too high."""
    return 133.322 * 10 ** (9.024 - 5920 / temperature)


def steel_share(pressure: float, radius: float, wall: float, yield_strength: float = 420e6, use: float = 0.9) -> tuple[float, float]:
    """Share of the wall that is reinforcement round it and upwards, for `pressure` on a cylinder. Concrete carries no tension."""
    return pressure * radius / wall / yield_strength / use, pressure * radius / 2 / wall / yield_strength / use


def thinning(distance: float, wind: float = 1.0) -> float:
    """s/m^3 on the axis of a cloud from the ground in stable air, Pasquill F, open country (Briggs)."""
    across = 0.04 * distance / math.sqrt(1 + 1e-4 * distance)
    up = 0.016 * distance / (1 + 3e-4 * distance)
    return 1 / (math.pi * wind * across * up)


def leaked(activity: float, decay: float, leak: float, end: float) -> float:
    """Bq that leave a closed room until `end` s; `leak` share a second."""
    whole = decay + leak
    return activity * leak / whole * (1 - math.exp(-whole * end))
