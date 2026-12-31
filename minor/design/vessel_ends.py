"""Head, cover, flange and openings of the vessel, by formulas for shells and plates. Units: m, N, Pa, K, W."""

import math

import numpy as np

POISSON = 0.3


def dished_head(pressure: float, radius: float, depth: float, strength: float, knuckle_share: float = 0.17) -> dict[str, float]:
    """Thickness of a shallow head under inside `pressure`: crown as part of a sphere, bend at the edge by the factor of the ASME code
    for torispherical heads, M = (3 + sqrt(L/r)) / 4. `knuckle_share`: radius of the bend over that of the crown."""
    crown = (radius**2 + depth**2) / 2 / depth
    bend = (3 + math.sqrt(1 / knuckle_share)) / 4
    return {"crown": crown, "bend_factor": bend, "needed": pressure * crown * bend / (2 * strength - 0.2 * pressure)}


def flat_cover(pressure: float, radius: float, strength: float) -> float:
    """Thickness of a round plate that lies on its edge; largest stress 3 (3 + nu) / 8 p a^2 / t^2 in the middle."""
    return radius * math.sqrt(3 * (3 + POISSON) / 8 * pressure / strength)


def ring_twist(weight: float, radius: float, arm: float, width: float, height: float) -> float:
    """Pa in a ring on whose circle `weight` N hangs `arm` m beside its support: M R / (b h^2 / 6)."""
    moment = weight / 2 / math.pi / radius * arm
    return 6 * moment * radius / width / height**2


def opening(diameter: float, wall: float, needed: float) -> dict[str, float]:
    """Replacement of area: cross-section taken out of the needed wall, what the spare wall gives within one diameter, and the rest."""
    lost, spare = diameter * needed, diameter * max(wall - needed, 0.0)
    return {"lost": lost, "spare": spare, "to_add": max(lost - spare, 0.0)}


def hot_edge(temperature, radius: float, wall: float, modulus: float, expansion: float, length: float = 3.0, cells: int = 1200) -> dict[str, float]:
    """Stress in a long cylinder whose temperature changes along it. `temperature(x)` K, x from -length to length.

    Beam on an elastic foundation: D w'''' + E t / R^2 (w - R alpha T) = 0, free ends far away.
    """
    x = np.linspace(-length, length, cells + 1)
    h = x[1] - x[0]
    free = radius * expansion * np.array([temperature(v) for v in x])
    stiff = modulus * wall**3 / 12 / (1 - POISSON**2)
    ground = modulus * wall / radius**2
    curve = np.zeros((cells - 1, cells + 1))
    rows = np.arange(cells - 1)
    curve[rows, rows], curve[rows, rows + 1], curve[rows, rows + 2] = 1 / h**2, -2 / h**2, 1 / h**2
    w = np.linalg.solve(stiff * curve.T @ curve + ground * np.eye(cells + 1), ground * free)  # least energy
    bend = np.concatenate([[0], stiff * curve @ w, [0]]) * 6 / wall**2
    hoop = modulus * (w - free) / radius
    both = [np.sqrt(a**2 + b**2 - a * b) for a, b in ((bend, hoop + POISSON * bend), (-bend, hoop - POISSON * bend))]
    return {"bending": float(np.abs(bend).max()), "hoop": float(np.abs(hoop).max()), "equivalent": float(np.max(both))}


def fin(wall: float, conductivity: float, film: float) -> float:
    """m over which the temperature along a wall settles when it gives heat to its sides, `film` W/(m^2 K) in all."""
    return math.sqrt(conductivity * wall / film)
