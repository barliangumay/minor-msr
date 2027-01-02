"""Heat from a hot pipe into the concrete it goes through, with water tubes in the concrete along the pipe.

Across the pipe the tubes are line sinks on a circle, a plane problem with a closed solution. Along the pipe and with
time the circle becomes a ring that takes the same heat, in cells in radius and length.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class Hole:
    pipe: float  # outside radius, m
    insulation: float  # thickness, m; it fills the hole
    insulates: float  # W/(m K) of it
    length: float  # of the concrete along the pipe
    radius: float  # of the concrete round it; no heat through there
    conducts: float  # W/(m K) of the concrete
    holds: float  # J/(m^3 K) of the concrete
    tubes: int = 0  # with water in them
    circle: float = 0.06  # m from the hole to the middle of the tubes
    tube: float = 0.0125  # outside radius
    bore: float = 0.010  # inside radius
    steel: float = 15.0  # W/(m K)
    film: float = 3000.0  # W/(m^2 K) of the water

    @property
    def hole(self) -> float:
        return self.pipe + self.insulation

    def through_insulation(self) -> float:
        """W/(m K): heat for each metre of pipe and kelvin."""
        return 2 * math.pi * self.insulates / math.log(self.hole / self.pipe)

    def to_water(self) -> tuple[float, float]:
        """W/(m K) from the concrete outside the circle to the water, and K of the hottest place at the hole over its mean for each W/m.

        Equal tubes as line sinks, each with an image in the hole, so that no heat but that of the pipe crosses its edge."""
        n, ring = self.tubes, self.hole + self.circle
        near = math.log(n * self.tube / ring) + math.log(1 - (self.hole / ring) ** (2 * n))
        wall = math.log(self.tube / self.bore) / (2 * math.pi * self.steel) + 1 / (2 * math.pi * self.bore * self.film)
        resistance = (-near / (2 * math.pi * self.conducts) + wall) / n
        return 1 / resistance, 2 * math.log(1 + (self.hole / ring) ** n) / (2 * math.pi * self.conducts * n)


class Concrete:
    """Cells in radius and length. Heat comes from the pipe and goes to the water and at the two ends."""

    def __init__(self, hole: Hole, hot: float, ends: tuple[float, float], water: float, end_film: float, cells: tuple[int, int] = (60, 60)):
        self.hole, self.hot = hole, hot
        across, along = cells
        edges = np.geomspace(hole.hole, hole.radius, across + 1)
        self.edges, self.middle = edges, np.sqrt(edges[1:] * edges[:-1])
        dz = hole.length / along
        self.volume = np.repeat(math.pi * np.diff(edges**2)[:, None] * dz, along, axis=1)
        k, area = hole.conducts, math.pi * np.diff(edges**2)
        outwards = 2 * math.pi * k * dz / np.log(self.middle[1:] / self.middle[:-1])
        lengthwise = k * area / dz
        size = across * along
        self.shape = (across, along)
        main, right = np.zeros(self.shape), np.zeros(self.shape)
        radial = np.repeat(outwards[:, None], along, axis=1)
        main[:-1] += radial
        main[1:] += radial
        axial = np.repeat(lengthwise[:, None], along, axis=1)
        axial[:, -1] = 0
        main += axial
        main[:, 1:] += axial[:, :-1]
        # the pipe, through insulation and half a cell
        self.inner = dz / (1 / hole.through_insulation() + math.log(self.middle[0] / hole.hole) / (2 * math.pi * k))
        main[0] += self.inner
        right[0] += self.inner * hot
        face = area / (1 / end_film + dz / 2 / k)
        for place, gas in ((0, ends[0]), (-1, ends[1])):
            main[:, place] += face
            right[:, place] += face * gas
        self.sink = np.zeros(self.shape)
        if hole.tubes:
            ring = hole.hole + hole.circle
            self.sink[np.searchsorted(edges, ring) - 1] = hole.to_water()[0] * dz
            main += self.sink
            right += self.sink * water
        self.water, self.dz = water, dz
        self.matrix = diags([main.ravel(), -axial.ravel()[:-1], -axial.ravel()[:-1], -radial.ravel(), -radial.ravel()], [0, 1, -1, along, -along], shape=(size, size), format="csc")
        self.right = right.ravel()

    def steady(self) -> np.ndarray:
        return splu(self.matrix).solve(self.right).reshape(self.shape)

    def heat(self, field: np.ndarray) -> tuple[float, float]:
        """W from the pipe, and W into the water."""
        return float((self.inner * (self.hot - field[0])).sum()), float((self.sink * (field - self.water)).sum())

    def edge(self, field: np.ndarray) -> np.ndarray:
        """K of the concrete at the hole along the pipe, at the hottest place between two tubes."""
        flux = self.inner * (self.hot - field[0]) / self.dz  # W/m
        more = self.hole.to_water()[1] if self.hole.tubes else 0.0
        return self.hot - flux / self.hole.through_insulation() + flux * more

    def outside(self, field: np.ndarray, far: float) -> float:
        """K, hottest concrete at least `far` m from the hole."""
        return float(field[self.middle >= self.hole.hole + far].max())

    def warm_up(self, start: np.ndarray, until: float, step: float) -> tuple[np.ndarray, np.ndarray]:
        """s and K of the hottest concrete at the hole from `start` on."""
        store = self.stores() / step
        solver = splu((self.matrix + diags(store, format="csc")).tocsc())
        field, times, seen = start.ravel(), [0.0], [float(self.edge(start).max())]
        for number in range(1, round(until / step) + 1):
            field = solver.solve(store * field + self.right)
            times.append(number * step)
            seen.append(float(self.edge(field.reshape(self.shape)).max()))
        return np.array(times), np.array(seen)

    def stores(self) -> np.ndarray:
        return (self.hole.holds * self.volume).ravel()
