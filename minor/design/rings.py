"""Flow in the channels of a round core when the pressure under and over it is uneven.

The core is cut into rings. Salt rises in each through straight laminar channels and collects over the core, where it
runs inwards to a riser in the middle. No salt crosses from channel to channel inside the graphite, and the graphite
carries no heat sideways.

Momentum of the salt over the core, `h` high, with the radial speed u = Q(r) / (2 pi r h) inwards:

    d(r h rho u^2)/dr = -r h dp/dr + r tau,    tau = 2 f rho u^2 / 8

The channels bring no momentum along the radius. Under the riser the pressure is taken as that at its rim.
"""

import math

import numpy as np

GRAVITY = 9.80665


def collected(radius: np.ndarray, edges: np.ndarray, flow: np.ndarray, height: float, density: float, riser: float, friction: float) -> np.ndarray:
    """Pa over the core in each ring, less that at its edge. `flow`: m^3/s of each ring."""
    through = np.concatenate([[0.0], np.cumsum(flow)])  # of all rings inside an edge
    rim = max(int(np.searchsorted(edges, riser)), 1)
    speed = np.zeros(edges.size)
    speed[rim:] = (through[rim:] - through[-1]) / (2 * math.pi * edges[rim:] * height)  # 0 at the outer edge, inwards negative
    square = density * speed**2
    drag = np.zeros(edges.size)
    drag[rim:] = friction / 4 * square[rim:] / height
    # dp/dr = -(1/r) d(r rho u^2)/dr + drag, from the outer edge inwards; u < 0, so drag lowers the pressure inwards
    at_edge = np.zeros(edges.size)
    for i in range(edges.size - 2, rim - 1, -1):
        step, middle = edges[i + 1] - edges[i], (edges[i + 1] + edges[i]) / 2
        at_edge[i] = at_edge[i + 1] + (edges[i + 1] * square[i + 1] - edges[i] * square[i]) / middle - (drag[i] + drag[i + 1]) / 2 * step
    at_edge[:rim] = at_edge[rim]
    return np.interp(radius, edges, at_edge)


def spread(edges: np.ndarray, power: np.ndarray, whole: float, drop: float, below: np.ndarray, salt, inlet: float, rise: float, tall: float,
           height: float | None, riser: float, friction: float = 0.02, weight: bool = True) -> dict[str, np.ndarray]:
    """Flow of each ring over the mean, and K at its outlet.

    `power`: of each ring over the mean; `whole`: m^3/s; `drop`: Pa along the channels at the mean flow and temperature; `below`: Pa under
    each ring, any level; `height`: m free over the core, None for even pressure there; `weight`: count that hot salt is lighter and thinner.
    """
    area = np.diff(edges**2) * math.pi
    radius, middle = (edges[1:] + edges[:-1]) / 2, inlet + rise / 2
    density, thick = salt.density(middle), salt.viscosity(middle)
    mean = whole / area.sum()
    part = np.ones(area.size)
    lift = GRAVITY * tall * (salt.density(inlet) - salt.density(inlet + rise)) if weight else 0.0
    share = min(0.05, 0.05 * drop / max(lift, 1e-9))  # of each correction; weight that outdoes friction makes it stiff
    grid = np.linspace(inlet - 5, inlet + 5 * abs(rise), 6000)
    dense, runny = (np.array([f(t) for t in grid]) for f in (salt.density, salt.viscosity))
    for _ in range(200000):
        warm = inlet + rise * power / part / 2
        over = np.zeros(area.size) if height is None else collected(radius, edges, part * mean * area, height, density, riser, friction)
        push = below - over
        resists = np.full(area.size, drop)
        if weight:
            push = push + GRAVITY * tall * (density - np.interp(warm, grid, dense))
            resists = drop * np.interp(warm, grid, runny) / thick
        level = (area.sum() - (area * push / resists).sum()) / (area / resists).sum()
        new = np.maximum((push + level) / resists, 0.02)
        if np.abs(new - part).max() < 1e-6:
            break
        part = part + share * (new - part)
    else:
        raise RuntimeError("the flow of the rings does not settle")
    part = part / np.average(part, weights=area)
    return {"radius": radius, "flow": part, "outlet": inlet + rise * power / part, "over": over}
