"""Steam generator with supercritical water in the tubes and coolant salt outside, as in the MSBR.

The properties of water come in as a function, because no table of them is part of this package. Units: m, kg, s, K, W, Pa.
"""

import math
from dataclasses import dataclass

from minor.thermal.friction import pipe as pipe_friction
from minor.thermal.friction import tube_bank
from minor.thermal.heat_transfer import bank_colburn, wall_resistance


@dataclass(frozen=True)
class SteamGenerator:
    tubes: int
    outer: float
    wall: float
    pitch: float
    shell: float  # inside diameter
    spacing: float  # of the baffles
    conductivity: float  # of the tube wall

    @property
    def inner(self) -> float:
        return self.outer - 2 * self.wall

    @property
    def across(self) -> float:
        """Free area for salt between the tubes on the middle line, over one baffle space."""
        return self.shell * self.spacing * (1 - self.outer / self.pitch)

    def salt_volume(self, length: float) -> float:
        return length * math.pi / 4 * (self.shell**2 - self.tubes * self.outer**2)


def _swenson(speed: float, bore: float, bulk: dict, wall: dict, bulk_kelvin: float, wall_kelvin: float) -> float:
    """W/(m^2 K) for water over its critical pressure in a tube; `speed` kg/(m^2 s). Swenson, Carver, Kakarala, J. Heat Transfer 87 (1965) 477."""
    mean = (wall["h"] - bulk["h"]) / (wall_kelvin - bulk_kelvin) if abs(wall_kelvin - bulk_kelvin) > 1e-3 else wall["cp"]
    prandtl = mean * wall["mu"] / wall["k"]
    reynolds = speed * bore / wall["mu"]
    return 0.00459 * wall["k"] / bore * reynolds**0.923 * prandtl**0.613 * (wall["rho"] / bulk["rho"]) ** 0.231


def size(part: SteamGenerator, salt, salt_flow: float, hot: float, water, feed: float, steam: float, pressure: float, salt_cold: float, pieces: int = 60) -> dict[str, float]:
    """Area for the heat that `salt_flow` gives between `hot` and `salt_cold`. `water(kelvin or None, h or None)` gives a dict with
    h, t, rho, mu, k, cp at `pressure`. Marches in equal steps of heat from the cold end; both streams run against each other."""
    heat = salt_flow * salt.heat_capacity((hot + salt_cold) / 2) * (hot - salt_cold)
    low, high = water(feed, None)["h"], water(steam, None)["h"]
    flow = heat / (high - low)
    speed = flow / part.tubes / (math.pi / 4 * part.inner**2)
    solid = wall_resistance(part.outer, part.inner, part.conductivity)
    mass_speed, ratio = salt_flow / part.across, part.pitch / part.outer
    area, coldest, tube_drop, bank = 0.0, math.inf, 0.0, 0.0
    for i in range(pieces):
        x = (i + 0.5) / pieces
        inside = water(None, low + x * (high - low))
        t_salt = salt_cold + x * (hot - salt_cold)
        mu, cp, k = salt.viscosity(t_salt), salt.heat_capacity(t_salt), salt.conductivity(t_salt)
        reynolds = mass_speed * part.outer / mu
        shell = bank_colburn(reynolds, ratio) * cp * mass_speed / (mu * cp / k) ** (2 / 3)
        a, b = inside["t"], t_salt
        for _ in range(30):  # temperature of the inside of the tube
            wall = (a + b) / 2
            film = _swenson(speed, part.inner, inside, water(wall, None), inside["t"], wall)
            taken = film * part.inner / part.outer * (wall - inside["t"])  # per outer area
            given = (t_salt - wall) / (solid + 1 / shell)
            a, b = (wall, b) if given > taken else (a, wall)
        area += heat / pieces / taken
        coldest = min(coldest, t_salt - taken / shell)
        tube_drop += heat / pieces / taken * pipe_friction(speed * part.inner / inside["mu"]) / part.inner * speed**2 / 2 / inside["rho"]
        bank += heat / pieces / taken * tube_bank(reynolds, ratio) * 2 * mass_speed**2 / salt.density(t_salt)
    length = area / (part.tubes * math.pi * part.outer)
    rows = part.shell / (part.pitch * math.sqrt(3) / 2) * 0.7  # crossed in one pass, 0.7 of the diameter
    return {"heat": heat, "water_flow": flow, "area": area, "length": length, "salt_volume": part.salt_volume(length), "coldest_salt_wall": coldest,
            "tube_drop": tube_drop / area * length, "shell_drop": bank / area * rows * length / part.spacing, "salt_speed": mass_speed / salt.density((hot + salt_cold) / 2)}
