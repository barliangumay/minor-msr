"""Where the pipes of one fuel loop run, as points (x from the axis of the core, y across, z above the
middle of the core, m). One loop; the other is its mirror image.

The circuit study takes its pipe length from here, so that the drawing and the balance have one
source. Adopted on 29 December 2026.
"""

import math

NOZZLE = 0.8  # m, of the vessel's pipes from its axis: assumed
HEAD = 0.8  # m, depth of the vessel heads: assumed
ABOVE = 0.9  # m, pump over the top of the tubes: assumed


def fuel_loop(design: dict, limits: dict) -> dict:
    """`hot` from the vessel through the pump to the exchanger, `cold` back to the vessel, `pump`."""
    hx = design["exchanger"]
    half = design["core"]["diameter"] / 200
    outer = half + limits["reflector_thickness"]
    low, high = (design["layout"]["exchanger_lift"] + sign * hx["tube_length"] / 2 for sign in (-1, 1))
    axis = outer + limits["loop_clearance"] + hx["shell_diameter"] / 2
    top, under, side = high + ABOVE, -half - HEAD - 0.7, 0.55
    pump = [outer + 0.6, 0.0, top]
    nozzle = outer + 0.8 * HEAD  # height of the pipe ends on the two heads
    hot = [[NOZZLE, side, nozzle], [NOZZLE, side, top], [NOZZLE, 0.0, top], pump, [axis, 0.0, top], [axis, 0.0, high + 0.3]]
    cold = [[axis, 0.0, low - 0.3], [axis, 0.0, under], [NOZZLE, 0.0, under], [NOZZLE, 0.0, -nozzle]]
    return {"hot": hot, "cold": cold, "pump": pump}


def length(points) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False))
