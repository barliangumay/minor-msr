"""Temperatures across a round fuel channel in graphite.

Fission heats the salt from inside, so its slow layer at the wall gets hotter than the mean, most
of all in laminar flow (Poppendiek's effect). Gamma heat from the graphite adds to it. The energy
balance over the radius is integrated, with van Driest's damping near the wall and Reichardt's
eddy viscosity in the middle: `wall_over_mean` for developed flow, `wall_rise` along a channel of
finite length. In laminar salt the layer needs hundreds of diameters to heat up, more than a
channel has.
"""

from functools import lru_cache

import numpy as np

LAMINAR, TURBULENT = 2300.0, 4000.0  # Reynolds numbers; between them the two are blended
PRANDTL_TURBULENT = 0.9
POINTS = 4000
CHANNEL_HEIGHTS = np.linspace(0, 1, 61)  # from inlet to outlet
CELLS, STEPS_PER_HEIGHT = 120, 4


def _eddy(reynolds: float, y):
    """Eddy over molecular viscosity at distances y from the wall, in units of the radius."""
    friction = (0.79 * np.log(reynolds) - 1.64) ** -2  # Petukhov, smooth pipe
    shear = reynolds * (friction / 8) ** 0.5  # friction Reynolds number on the diameter
    half, r = shear / 2, 1 - y
    # Reichardt, damped at the wall
    return 0.4 * half / 6 * (1 - r**2) * (1 + 2 * r**2) * (1 - np.exp(-half * y / 26)) ** 2


def _turbulent(reynolds: float, prandtl: float) -> tuple[float, float]:
    y = np.linspace(0, 1, POINTS) ** 3  # dense at the wall
    return _wall(y, 1 - y, _eddy(reynolds, y), prandtl)


def _wall(y, r, eddy, prandtl):
    def over(f):  # integral from the wall inwards
        return np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(y))])

    speed = over(r / (1 + eddy))
    total = over(speed * r)
    speed = speed / (2 * total[-1])  # mean 1
    inner = total[-1] - total  # flow between the axis and r, over twice the total
    share = inner / total[-1]
    conductivity = 1 + prandtl / PRANDTL_TURBULENT * eddy
    inside = np.maximum(r, 1e-12)
    # heat flux at r over that at the wall: the salt inside r warms at the mean rate
    wall_flux = share / inside
    # heat made in the salt: what is made inside r minus what warms the salt there
    own_flux = (share - r**2) / inside
    drops = over(wall_flux / conductivity), over(own_flux / conductivity)
    mean = [2 * np.trapezoid(drop * speed * r, y) for drop in drops]
    # in units of flux x diameter / k and of heat x diameter^2 / k
    return mean[0] / 2, mean[1] / 8


@lru_cache(maxsize=4096)
def wall_over_mean(reynolds: float, prandtl: float) -> tuple[float, float]:
    """Wall minus mean salt temperature, as (a, b) of a q_wall D / k + b q_salt D^2 / k.

    q_wall (W/m^2) enters at the wall, q_salt (W/m^3) is made in the salt.
    """
    if not (reynolds > 0 and prandtl > 0):
        raise ValueError(f"need Re > 0 and Pr > 0, got {reynolds}, {prandtl}")
    laminar = 11 / 48, 1 / 64
    if reynolds <= LAMINAR:
        return laminar
    mixed = _turbulent(max(reynolds, TURBULENT), prandtl)
    share = min((reynolds - LAMINAR) / (TURBULENT - LAMINAR), 1.0)
    return tuple(float((1 - share) * a + share * b) for a, b in zip(laminar, mixed, strict=True))


def axial_shape(peak, heights=CHANNEL_HEIGHTS):
    """Cosines over the height with mean 1 and the given peak, and their integrals from the inlet."""
    angles = np.linspace(1e-3, np.pi / 2, 400)
    angle = np.interp(peak, angles / np.sin(angles), angles)[..., None]
    x = 2 * np.asarray(heights) - 1
    return angle / np.sin(angle) * np.cos(angle * x), (np.sin(angle * x) / np.sin(angle) + 1) / 2


def _march(eddy, y, graetz, peak, prandtl):
    """Wall minus mean along the channel for wall heating and for heat in the salt, from the inlet.

    G u dT/dx = 4 (1/r) d/dr (r K dT/dr) + s(x), with G = Re Pr D / L, finite volumes in r and
    implicit steps in x. `y` are the faces of the cells, `eddy` is given there.
    """
    r = 1 - y
    area = r[:-1] ** 2 - r[1:] ** 2  # shares of the cross section
    middle = (y[1:] + y[:-1]) / 2
    # momentum: (1 + eddy) du/dy goes with r
    slope = r / (1 + eddy)
    speed = np.concatenate([[0], np.cumsum((slope[1:] + slope[:-1]) / 2 * np.diff(y))])
    speed = (speed[1:] + speed[:-1]) / 2
    speed = speed / (speed @ area)
    # resistance from the wall inwards, between the middles of the cells
    resistance = 1 / (1 + prandtl / PRANDTL_TURBULENT * eddy)
    path = np.concatenate([[0], np.cumsum((resistance[1:] + resistance[:-1]) / 2 * np.diff(y))])
    path = np.interp(middle, y, path)
    link = 8 * r[1:-1] / np.diff(path)
    diffusion = np.zeros((len(area), len(area)))
    i = np.arange(len(link))
    diffusion[i, i] += link
    diffusion[i + 1, i + 1] += link
    diffusion[i, i + 1] -= link
    diffusion[i + 1, i] -= link

    steps = (len(CHANNEL_HEIGHTS) - 1) * STEPS_PER_HEIGHT
    capacity = graetz * speed * area * steps
    inverse = np.linalg.inv(np.diag(capacity) + diffusion)
    source = np.stack([np.zeros_like(area), area], axis=1)
    source[0, 0] = 4.0  # all wall heat enters the first cell
    shape, _ = axial_shape(np.asarray(peak), (np.arange(steps) + 0.5) / steps)
    end, _ = axial_shape(np.asarray(peak))
    state = np.zeros((len(area), 2))
    out = np.zeros((len(CHANNEL_HEIGHTS), 2))
    for n in range(steps):
        state = inverse @ (capacity[:, None] * state + source * shape[n])
        if (n + 1) % STEPS_PER_HEIGHT == 0:
            k = (n + 1) // STEPS_PER_HEIGHT
            out[k] = state[0] - (speed * area) @ state
            # half a cell from the first middle to the wall, where only the wall heat flows
            out[k, 0] += path[0] / 2 * end[k]
    return out.T


GRAETZ = np.geomspace(0.5, 2e4, 24)
REYNOLDS = np.array([LAMINAR, TURBULENT, 5e3, 6e3, 7.5e3, 1e4, 1.4e4, 2e4, 3e4, 4.5e4, 7e4, 1e5])
PEAKS = np.array([1.0, 1.15, 1.3, 1.45, np.pi / 2])


@lru_cache(maxsize=8)
def _rise_table(prandtl: float):
    faces = np.linspace(0, 1, CELLS + 1)
    out = np.empty((len(REYNOLDS), len(GRAETZ), len(PEAKS), 2, len(CHANNEL_HEIGHTS)))
    for i, reynolds in enumerate(REYNOLDS):
        y = faces ** (1.5 if i == 0 else 2.5)
        eddy = np.zeros_like(y) if i == 0 else _eddy(reynolds, y)
        for j, graetz in enumerate(GRAETZ):
            for k, peak in enumerate(PEAKS):
                out[i, j, k] = _march(eddy, y, graetz, peak, prandtl)
    return out


def wall_rise(reynolds, graetz, peak, prandtl: float):
    """Wall minus mean salt temperature at CHANNEL_HEIGHTS, as (a, b) of a q_wall D / k + b q_salt
    D^2 / k with the axial means of both heats. `graetz` is Re Pr D / L, `peak` the axial peak.

    Takes arrays of one shape; the heights are the last axis. Between laminar and turbulent flow,
    and between the points of the table, values are interpolated.
    """
    table = _rise_table(float(prandtl))

    def place(value, points):
        value = np.clip(value, points[0], points[-1])
        i = np.clip(np.searchsorted(points, value) - 1, 0, len(points) - 2)
        return i, (value - points[i]) / (points[i + 1] - points[i])

    i, u = place(np.log(np.asarray(reynolds, dtype=float)), np.log(REYNOLDS))
    j, v = place(np.log(np.asarray(graetz, dtype=float)), np.log(GRAETZ))
    k, w = place(np.asarray(peak, dtype=float), PEAKS)
    total = 0.0
    for a, x in ((0, 1 - u), (1, u)):
        for b, y in ((0, 1 - v), (1, v)):
            for c, z in ((0, 1 - w), (1, w)):
                total = total + (x * y * z)[..., None, None] * table[i + a, j + b, k + c]
    return total[..., 0, :], total[..., 1, :]


def graphite_rise(inner: float, outer: float, heat: float, conductivity: float) -> float:
    """Hottest graphite over the channel wall, K: an annulus cooled inside (radii in m)."""
    return heat / (4 * conductivity) * (2 * outer**2 * np.log(outer / inner) - outer**2 + inner**2)
