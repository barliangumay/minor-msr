"""Uniform X-Y or R-Z cells. Arrays are indexed [j, i], that is [y, x] or [z, r].

With `radial`, x is the radius from the axis, y the height and a cell a ring.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int
    width: float  # m, along x
    height: float  # m, along y
    radial: bool = False

    def __post_init__(self):
        for name in ("nx", "ny"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        for name in ("width", "height"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be > 0 m, got {value!r}")

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    @property
    def dx(self) -> float:
        return self.width / self.nx

    @property
    def dy(self) -> float:
        return self.height / self.ny

    @property
    def x_edges(self) -> np.ndarray:
        return np.arange(self.nx + 1) * self.dx

    @property
    def y_edges(self) -> np.ndarray:
        return np.arange(self.ny + 1) * self.dy

    @property
    def steps(self) -> tuple[np.ndarray, np.ndarray]:
        """Width along x and along y of every cell."""
        return (np.broadcast_to(self.dx, self.shape),
                np.broadcast_to(np.reshape(self.dy, (-1, 1)), self.shape))

    @property
    def x(self) -> np.ndarray:
        return (np.arange(self.nx) + 0.5) * self.dx

    @property
    def y(self) -> np.ndarray:
        return (np.arange(self.ny) + 0.5) * self.dy

    @property
    def volumes(self) -> np.ndarray:
        # m^3, for a depth of 1 m, or of the full ring
        depth = 2 * np.pi * self.x if self.radial else np.ones(self.nx)
        return np.broadcast_to(depth * self.dx * self.dy, self.shape).copy()

    @property
    def x_weights(self) -> tuple[np.ndarray, np.ndarray]:
        """Area of the low and the high x face of each column over the mean area of its cells."""
        if not self.radial:
            return np.ones(self.nx), np.ones(self.nx)
        edges = self.x_edges
        return edges[:-1] / self.x, edges[1:] / self.x


class GradedGrid(Grid):
    """A grid with its own cell edges, m: `dx`, `dy` are then the width of every column and row."""

    def __init__(self, x_edges, y_edges, radial: bool = False):
        edges = [np.asarray(e, dtype=float) for e in (x_edges, y_edges)]
        for name, e in zip(("x_edges", "y_edges"), edges, strict=True):
            if not (e.ndim == 1 and e.size > 1 and e[0] == 0 and (np.diff(e) > 0).all()):
                raise ValueError(f"{name} must rise from 0")
        for name, value in (("nx", edges[0].size - 1), ("ny", edges[1].size - 1),
                            ("width", float(edges[0][-1])), ("height", float(edges[1][-1])),
                            ("radial", radial), ("_edges", edges)):
            object.__setattr__(self, name, value)

    x_edges = property(lambda self: self._edges[0])
    y_edges = property(lambda self: self._edges[1])
    dx = property(lambda self: np.diff(self._edges[0]))
    dy = property(lambda self: np.diff(self._edges[1]))
    x = property(lambda self: (self._edges[0][:-1] + self._edges[0][1:]) / 2)
    y = property(lambda self: (self._edges[1][:-1] + self._edges[1][1:]) / 2)

    @property
    def volumes(self) -> np.ndarray:
        depth = 2 * np.pi * self.x if self.radial else 1.0
        return (depth * self.dx) * self.dy[:, None]


def refine(edges, surfaces, finest: float, ratio: float = 1.6) -> np.ndarray:
    """`edges` with cells of width `finest` on both sides of each surface, growing by `ratio`
    up to the widest cell of `edges`."""
    edges = np.asarray(edges, dtype=float)
    low, high, largest = edges[0], edges[-1], np.diff(edges).max()
    kept, added = edges, []
    for surface in surfaces:
        reach, width, points = 0.0, finest, [surface]
        while width < largest:
            reach += width
            points += [surface - reach, surface + reach]
            width *= ratio
        added += [v for v in points
                  if low < v < high and (v == surface or min(v - low, high - v) > largest / 4)]
        kept = kept[(np.abs(kept - surface) > reach + largest / 2) | (kept == low) | (kept == high)]
    merged = np.unique(np.round(np.concatenate([kept, added]), 12))
    parts = [
        np.linspace(a, b, int(np.ceil((b - a) / largest * (1 - 1e-9))) + 1)[:-1]
        for a, b in zip(merged[:-1], merged[1:], strict=True)
    ]
    return np.concatenate([*parts, [high]])


def halve(edges) -> np.ndarray:
    edges = np.asarray(edges, dtype=float)
    return np.sort(np.concatenate([edges, (edges[:-1] + edges[1:]) / 2]))
