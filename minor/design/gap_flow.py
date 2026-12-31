"""Turbulent flow down a narrow gap round a cylinder, fed by a few pipes at the top.

The gap is unrolled. With the width b, the speed u and the friction factor f of a channel with the hydraulic diameter 2 b,

    grad p = -f / (2 b) * rho |u| u / 2,    div(b u) = feed

The friction factor follows the Reynolds number of each place. Momentum of the salt is left out, so a jet spreads at once.
"""

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from minor.design.circuit import friction


def widths(count: int, gap: float, aside: float) -> np.ndarray:
    """Width of the gap in `count` strips round the cylinder that stands `aside` m out of the middle; widest at the first."""
    return gap + aside * np.cos(2 * math.pi * (np.arange(count) + 0.5) / count)


def flow(radius: float, height: float, width: np.ndarray, feeds: list[tuple[float, float]], volume: float, density: float, viscosity: float,
         rows: int = 60, feed_width: float = 0.16) -> dict[str, np.ndarray]:
    """`feeds`: angle in rad and depth under the top in m of each pipe; each gives the same part of `volume`, m^3/s.

    Gives Pa in each cell (0 at the foot), m/s down and along, and m^3/s that leaves each strip at the foot. First index: strip; second: from the top.
    """
    strips = width.size
    wide, tall = 2 * math.pi * radius / strips, height / rows
    index = np.arange(strips * rows).reshape(strips, rows)
    source = np.zeros((strips, rows))
    angles, depths = 2 * math.pi * (np.arange(strips) + 0.5) / strips, (np.arange(rows) + 0.5) * tall
    for angle, depth in feeds:
        apart = np.abs((angles - angle + math.pi) % (2 * math.pi) - math.pi) * radius
        cells = (apart[:, None] <= max(feed_width / 2, wide / 2 * 1.001)) & (np.abs(depths[None, :] - depth) <= max(feed_width / 2, tall / 2 * 1.001))
        source[cells] += volume / len(feeds) / cells.sum()
    b = np.repeat(width[:, None], rows, axis=1)
    speed = np.full((strips, rows), volume / (width.sum() * wide))
    pressure = np.zeros((strips, rows))
    for _ in range(2000):
        factor = np.array([friction(r) for r in (density * speed * 2 * b / viscosity).ravel()]).reshape(b.shape)
        ease = 4 * b / (factor * density * np.maximum(speed, 1e-3)) * b  # m^2/s per Pa/m: b u = -ease grad p
        side = 2 / (1 / ease + 1 / np.roll(ease, -1, axis=0)) * tall / wide  # to the next strip
        down = 2 / (1 / ease[:, :-1] + 1 / ease[:, 1:]) * wide / tall
        out = 2 * ease[:, -1] * wide / tall
        rows_, cols, values = [], [], []

        def tie(a, c, g):
            for i, j, v in ((a, a, g), (c, c, g), (a, c, -g), (c, a, -g)):
                rows_.append(i.ravel()), cols.append(j.ravel()), values.append(v.ravel())  # noqa: B023

        tie(index, np.roll(index, -1, axis=0), side)
        tie(index[:, :-1], index[:, 1:], down)
        rows_.append(index[:, -1]), cols.append(index[:, -1]), values.append(out)
        new = spsolve(coo_matrix((np.concatenate(values), (np.concatenate(rows_), np.concatenate(cols)))).tocsr(), source.ravel()).reshape(b.shape)
        along = side * (new - np.roll(new, -1, axis=0)) / tall
        fall = np.concatenate([np.zeros((strips, 1)), down * (new[:, :-1] - new[:, 1:]), (out * new[:, -1])[:, None]], axis=1) / wide
        x, z = (along + np.roll(along, 1, axis=0)) / 2 / b, (fall[:, 1:] + fall[:, :-1]) / 2 / b
        found = np.hypot(x, z)
        if np.abs(found - speed).max() < 1e-4 * found.mean() and np.abs(new - pressure).max() < 1e-4 * new.max():
            break
        speed, pressure = np.sqrt(np.maximum(speed, 1e-6) * np.maximum(found, 1e-6)), new
    else:
        raise RuntimeError("the flow in the gap does not settle")
    return {"pressure": new, "down": z, "along": x, "speed": found, "leaves": out * new[:, -1]}


def down_the_gap(turning: float, down: float, gap: float, height: float, density: float, viscosity: float, steps: int = 2000) -> float:
    """m/s round the cylinder that are left of `turning` after `height` m, going `down` at m/s; friction on both walls acts against the whole speed."""
    for _ in range(steps):
        speed = math.hypot(down, turning)
        turning -= friction(density * speed * 2 * gap / viscosity) * speed * turning / 4 / gap / down * height / steps
    return turning
