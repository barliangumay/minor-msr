"""Activity that the coolant salt gets in the coils and carries out of the shield, and the dose from it.

Units: m, s, Bq, except photon attenuation in 1/cm and dose per fluence in Sv cm^2, as in `integral.RAYS`.
"""

import math

import numpy as np

from minor.design.integral import _exponential_integral_2

DELAYED_PER_FISSION = 0.0162  # uranium-235, thermal: Keepin's 0.0158 to ENDF/B's 0.0167


def precursors(born: float, decay: float, core_time: float, loop_time: float, flow: float) -> float:
    """Decays per s and m^3 of one group in the salt that leaves a well mixed core. `born` per s; plug flow outside for `loop_time`."""
    concentration = born / (flow * (decay * core_time + 1 - math.exp(-decay * loop_time)))
    return decay * concentration


def between(start: float, decay: float, begin: float, end: float) -> float:
    """Mean of start * exp(-decay * t) between two times after the core."""
    return start * (math.exp(-decay * begin) - math.exp(-decay * end)) / (decay * (end - begin))


def leaving(rate: float, decay: float, coil_time: float, loop_time: float, flow: float) -> float:
    """Bq/m^3 of coolant where it leaves the coils. `rate`: atoms made per s in all coils; `loop_time`: once round, coils included."""
    made = rate / flow * (1 - math.exp(-decay * coil_time)) / coil_time  # decays per s of what one pass makes, at its end
    return made / (1 - math.exp(-decay * loop_time))


def behind_wall(activity: float, photons: list[tuple[float, ...]], concrete: float) -> float:
    """Sv/h behind `concrete` m next to salt that fills a half space with `activity` Bq/m^3: more than any real vessel gives.

    `photons`: (number per decay, 1/cm in salt, 1/cm in concrete, Sv cm^2). Build-up 1 + mu x, as in `integral.shield`.
    """
    dose = 0.0
    for number, salt, wall, per_fluence in photons:
        paths = wall * concrete * 100
        dose += activity * 1e-6 * number / 2 / salt * _exponential_integral_2(max(paths, 1.0)) * (1 + paths) * per_fluence * 3600
    return dose


def beside_pipe(activity: float, photons: list[tuple[float, ...]], inside: float, distance: float, parts: int = 24) -> float:
    """Sv/h at `distance` m from the axis of a long pipe full of salt; the salt shades itself, the metal does not count."""
    dose, length = 0.0, 20 * distance
    radii = [inside * math.sqrt((i + 0.5) / parts) for i in range(parts)]
    angles = [2 * math.pi * (j + 0.5) / parts for j in range(parts)]
    heights = [distance * math.sinh(math.asinh(length / distance) * (k + 0.5) / parts) for k in range(parts)]
    widths = [math.asinh(length / distance) / parts * math.hypot(distance, h) for h in heights]
    volume = math.pi * inside**2 / parts**2  # m^2 of the cross section for each point
    for number, salt, _, per_fluence in photons:
        for r in radii:
            for a in angles:
                x, y = r * math.cos(a), r * math.sin(a)
                flat = math.hypot(distance - x, y)
                # way in the salt towards the point outside, in the plane
                ux, uy = (distance - x) / flat, -y / flat
                along = x * ux + y * uy
                chord = -along + math.sqrt(along**2 + inside**2 - r**2)
                for h, w in zip(heights, widths, strict=True):
                    way = math.hypot(flat, h)
                    paths = salt * 100 * chord * way / flat
                    dose += 2 * activity * volume * w * number * (1 + paths) * math.exp(-paths) / (4 * math.pi * (way * 100) ** 2) * per_fluence * 3600
    return dose


def through_gap(rod: float, gap: float, length: float, pairs: int = 2_000_000, seed: int = 1) -> float:
    """Area times solid angle that see each other up a straight gap round a rod, in the square of the unit used.

    Pairs of points, one at each end: the line between them must pass the rod. For gaps much shorter than `length`."""
    rng = np.random.default_rng(seed)
    points = []
    for _ in range(2):
        radius, angle = np.sqrt(rod**2 + ((rod + gap) ** 2 - rod**2) * rng.random(pairs)), 2 * math.pi * rng.random(pairs)
        points.append(np.array([radius * np.cos(angle), radius * np.sin(angle)]))
    way = points[1] - points[0]
    along = np.clip(-(points[0] * way).sum(0) / (way**2).sum(0), 0, 1)
    seen = float((np.hypot(*(points[0] + along * way)) >= rod).mean())
    return (math.pi * ((rod + gap) ** 2 - rod**2) / length) ** 2 * seen
