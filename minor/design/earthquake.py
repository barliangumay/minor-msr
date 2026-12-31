"""Vessel, tank and modules in an earthquake: pendulums, beams and waves. Units: m, kg, s, Pa, N."""

import math

GRAVITY = 9.81


def wave(radius: float, depth: float) -> float:
    """Hz of the first sideways wave in an upright round tank."""
    return math.sqrt(1.8412 * GRAVITY / radius * math.tanh(1.8412 * depth / radius)) / 2 / math.pi


def wave_height(radius: float, acceleration: float) -> float:
    """m that the wave rises at the wall for an `acceleration` of its swinging mass, in m/s^2: 0.837 R a / g."""
    return 0.837 * radius * acceleration / GRAVITY


def spectrum(frequency: float, ground: float = 0.3) -> float:
    """m/s^2 for 5 % damping, sideways: straight lines between the corners of US NRC Regulatory Guide 1.60, scaled to `ground` g."""
    corners = ((0.1, 0.0474), (0.25, 0.472), (2.5, 3.13), (9.0, 2.61), (33.0, 1.0), (100.0, 1.0))
    f = min(max(frequency, corners[0][0]), corners[-1][0])
    for (a, low), (b, high) in zip(corners, corners[1:], strict=False):
        if f <= b:
            share = math.log(f / a) / math.log(b / a)
            return ground * GRAVITY * low * (high / low) ** share
    return ground * GRAVITY


def hanging_tube(radius: float, wall: float, length: float, mass: float, modulus: float) -> dict[str, float]:
    """A tube fixed at its top with `mass` spread along it: Hz of bending with shear, stress and way of its foot per m/s^2."""
    inertia, area = math.pi * radius**3 * wall, 2 * math.pi * radius * wall
    each = mass / length
    bend = each * length**4 / 8 / modulus / inertia  # m per m/s^2
    shear = each * length**2 / 2 / (modulus / 2.6 * area / 2)
    way = bend + shear
    # Rayleigh with the shape under its own weight: the mean of y^2 over the mean of y is about 0.64 of the way of the foot
    return {"frequency": math.sqrt(1 / (0.64 * way)) / 2 / math.pi, "stress": each * length**2 / 2 * radius / inertia, "way": way}
