"""A rod pulled out while the reactor makes next to no power: one point for the neutrons, two for the heat.

Salt and graphite of the core warm without any cooling, so temperatures come out too high. Units: s, K, W, reactivity as a fraction.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Point:
    fractions: tuple[float, ...]  # delayed neutrons that are left with the salt going round
    decay: tuple[float, ...]
    generation: float
    salt_coefficient: float  # 1/K
    graphite_coefficient: float
    salt_capacity: float  # J/K of the salt in the core
    graphite_capacity: float
    graphite_share: float  # of the heat
    exchange: float  # W/K from graphite to salt

    @property
    def beta(self) -> float:
        return sum(self.fractions)


def shape(way: float) -> float:
    """Share of its worth that a rod has given back when it is out by `way` of the core: a sine of the flux over the height."""
    way = min(max(way, 0.0), 1.0)
    return way - math.sin(2 * math.pi * way) / 2 / math.pi


def pull(core: Point, worth: float, seconds: float, begin: float, trip: float, delay: float, hold: float, drop: float,
         after: float = 60.0, longest: float = 2000.0) -> dict[str, float]:
    """From `begin` W and critical, a rod with `worth` goes out in `seconds`. At `trip` W all others are let go `delay` s later,
    hold `hold` and fall in `drop` s. Peaks of power and of what salt and graphite warm by; `trip` may be infinite."""
    fractions, decay = np.array(core.fractions), np.array(core.decay)

    def reactivity(t, salt, graphite, let_go):
        rods = hold * min(max((t - let_go) / drop, 0.0), 1.0)
        return worth * shape(t / seconds) - rods + core.salt_coefficient * salt + core.graphite_coefficient * graphite

    def change(t, y, let_go=math.inf):
        power, precursors, salt, graphite = math.exp(y[0]), y[1:-2], y[-2], y[-1]
        rho = reactivity(t, salt, graphite, let_go)
        # precursors are kept over the power, so that nothing gets as small as the power at the start
        grow = (rho - core.beta) / core.generation + decay @ precursors
        passed = core.exchange * (graphite - salt)
        return np.concatenate([[grow], fractions / core.generation - (decay + grow) * precursors,
                               [((1 - core.graphite_share) * power + passed) / core.salt_capacity, (core.graphite_share * power - passed) / core.graphite_capacity]])

    def tripped(t, y):
        return y[0] - math.log(trip) if math.isfinite(trip) else -1.0

    tripped.terminal, tripped.direction = True, 1
    start = np.concatenate([[math.log(begin)], fractions / core.generation / decay, [0.0, 0.0]])
    options = dict(method="Radau", rtol=1e-7, atol=1e-9, max_step=1.0)
    parts = [solve_ivp(change, (0, longest), start, events=tripped, **options)]
    out = {"trip_at": math.inf}
    if parts[0].t_events and len(parts[0].t_events[0]):
        now = parts[0].t[-1]
        out["trip_at"] = now
        parts.append(solve_ivp(change, (now, now + delay + drop + after), parts[0].y[:, -1], args=(now + delay,), **options))
    times, values = (np.concatenate([p.t for p in parts]), np.concatenate([p.y for p in parts], axis=1))
    lead = np.array([reactivity(t, s, g, out["trip_at"] + delay) for t, s, g in zip(times, values[-2], values[-1], strict=True)])
    return out | {"power": float(np.exp(values[0].max())), "power_at": float(times[values[0].argmax()]), "salt_rise": float(values[-2].max()),
                  "graphite_rise": float(values[-1].max()), "reactivity": float(lead.max())}
