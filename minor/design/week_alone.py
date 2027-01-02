"""The week without power, no salt drained: fuel and coolant go round by their own weight. Units: m, kg, s, K, W, Pa.

Decay heat is made evenly in the fuel salt, wherever that is. It leaves in two ways: through the wall of the vessel to the closed gas
circuit (`integral.GasCooling`), and through the coils to the coolant, whose coolers radiate to boiling water (`coolant_alone`).
The graphite of the core is cut by height and gives heat to the salt in its channels and to the reflector. Reflector and
wall touch the salt in the gap between them. All flow is slow, so films are those of laminar flow. Left out: other flows in
other channels of the core, heat from cover and coils to the gas space, the heat capacity of metal.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from minor.components.network import Network
from minor.design.coolant_alone import STEAM, opened, radiated
from minor.design.integral import GRAPHITE_HEAT_CAPACITY, GasCooling, afterheat

CHANNEL, GAP, COILS = 4.36, 5.39, 3.66  # Nusselt numbers: even heat in a tube; two plates, one of them heated, on twice the gap; salt that hardly moves
GRID = np.arange(400.0, 1301.0, 25.0)


@dataclass(frozen=True)
class Plant:
    """What the week needs of the plant. Cells run along the flow; the gap runs downwards, the core upwards."""

    fuel: Network
    coolant: Network | None
    start_fuel: np.ndarray
    start_coolant: np.ndarray
    core_graphite: float  # kg
    reflector: float  # kg, beside, over and under the core
    channels: tuple[float, float]  # m^2 of their walls, m their diameter
    radii: tuple[float, float, float]  # of the core, outside of the reflector, inside of the vessel
    tall: float  # m of the reflector
    reflects: float  # W/(m K) of its graphite
    coils: tuple[float, float, float, float]  # m^2 outside, diameter outside and inside, m^2 K/W of metal and fouling
    wall: float  # m
    conducts: float  # W/(m K) of the wall
    gas: np.ndarray  # W/m^2 that leave the wall when its outside is at GRID
    loses: float  # m^2 of wall that gives heat off
    graphite_over: float = 0.0  # K of the graphite over its salt at the start


def split_gap(pipes, volume: float, high: float, radius: float, cells: int = 16):
    """The way back from the modules as two pipes: the six pipes, and the gap from the top of the reflector down to the lower plenum."""
    out = []
    for pipe in pipes:
        if pipe.name != "returns":
            out.append(pipe)
            continue
        *stub, gap, turns, mouths = pipe.losses
        length = high + radius
        out += [replace(pipe, end="rim", length=pipe.length - 2 * high, volume=pipe.volume - volume, rise=pipe.rise + length, losses=(*stub, mouths), cells=4),
                replace(pipe, name="gap", start="rim", length=2 * high, volume=volume, rise=-length, losses=(gap, turns), cells=cells)]
    return out


def gas_table(choices: dict, built: dict) -> tuple[np.ndarray, float]:
    """W/m^2 of bare wall by its outside temperature, and the area that counts."""
    size = built["size"]
    air = GasCooling(choices, size, size["wall"], size["ground"])
    return np.array([air.remove(t)["heat"] for t in GRID]) / air.vessel_area, air.vessel_area


def week(plant: Plant, power: float, radiators: float = 0.0, loops: float = 0.0, days: float = 7.0, heat=None, longest: float = 30.0, finer: float = 1.0,
         lumped: bool = False, hurry: bool = False, films: float = 1.0,
         behind: float = 0.0, flap: tuple[float, float, float] = (0.0, 1.0, 1.0), clogs: bool = False,
         later: tuple[float, np.ndarray] | None = None, until_frozen: bool = False) -> dict:
    """`loops`: share of the coolant loops that work, with `radiators` m^2 of cooler in them. `heat(t)` W, the plant model if not given.

    `films`: factor on every film of salt. `lumped`: as the older model `integral.without_power` sees it, with the fuel at rest, all heat and nearly
    all mass in the core at one temperature, and nothing between reflector and outside.
    `behind`: m^2 more, behind a flap as in `coolant_alone.opened`. `clogs`: salt that freezes in the gap stops the fuel for good.
    `later`: time in s from which the gas takes another table of heat, because some of its coolers are shut by then.
    `hurry` stops when the graphite has passed its peak, `until_frozen` when the first fuel is under its liquidus.
    """
    heat = heat or (lambda t: afterheat(t, power))
    fuel, salt = plant.fuel, plant.fuel.salt
    core, gap, tubes = (fuel.cells[n] for n in ("core", "gap", "tubes"))
    count, rows = core.stop - core.start, gap.stop - gap.start
    capacity = fuel.cell_mass * salt.heat_capacity(900.0)
    source = fuel.cell_mass / fuel.cell_mass.sum()
    if lumped:
        source, capacity = np.zeros(fuel.size), capacity.copy()
        source[core] = 1 / count
        capacity[core] += (capacity.sum() - capacity[core].sum()) / count
    k = films * salt.conductivity(900.0)
    area, diameter = plant.channels
    give = CHANNEL * k / diameter * area / count  # W/K between a slice of the core and its salt
    block = plant.core_graphite * GRAPHITE_HEAT_CAPACITY / count
    edge = plant.reflector * GRAPHITE_HEAT_CAPACITY / rows
    inner, outer, vessel = plant.radii
    if lumped:
        block, edge = block + 0.98 * plant.reflector * GRAPHITE_HEAT_CAPACITY / count, 0.02 * edge
    half = 2 * math.log(outer / inner) ** -1 * 2 * math.pi * plant.reflects * plant.tall / rows  # W/K of half the reflector, a slice
    film = GAP * k / 2 / (vessel - outer)
    beside, face = 2 * math.pi * outer * plant.tall / rows, plant.loses / rows
    # the part of each slice of the gap (they run downwards) that stands beside each slice of the core (they run upwards)
    down, up = np.arange(rows)[::-1, None] / rows, np.arange(count)[None] / count
    share = np.clip(np.minimum(down + 1 / rows, up + 1 / count) - np.maximum(down, up), 0, None) * rows

    def outside(gas):
        """Heat to the gas, inside of the wall, and what is next to the wall (salt, or the reflector if nothing is between), by the outside temperature."""
        within = GRID + gas * plant.wall / plant.conducts
        return gas, within, GRID + gas * face / half if lumped else within + gas / film

    tables = [(0.0, outside(plant.gas))] + ([(later[0], outside(later[1]))] if later else [])
    table = lambda t: [b for a, b in tables if t >= a][-1]  # noqa: E731

    x, y = plant.start_fuel.copy(), None
    blocks = x[core] + plant.graphite_over
    edges = (share @ blocks + x[gap]) / 2
    coolant = plant.coolant if loops else None
    if lumped:
        x = np.full(fuel.size, x[core].mean())
        blocks = x[core].copy()
        edges = np.full(rows, float(blocks[0]) - 20.0)
    if coolant:
        y = plant.start_coolant.copy()
        shell, cold = coolant.cells["shell"], coolant.cells["steam_generator"]
        second = coolant.salt
        metal, big, small, between = plant.coils
        across = loops * metal / (tubes.stop - tubes.start) / (1 / (CHANNEL * k / small * small / big) + between + big / (films * COILS * second.conductivity(800.0)))
        carries = coolant.cell_mass * second.heat_capacity(800.0)
        flow2, rest2 = np.zeros(coolant.basis.shape[1]), np.zeros(len(coolant.pumps))
    flow, rest = np.zeros(fuel.basis.shape[1]), np.zeros(len(fuel.pumps))

    def change(t, x, blocks, edges, y, flows, flows2):
        made = heat(t)
        rate = np.zeros(fuel.size) if lumped else fuel.transport(x, flows)
        rate = rate + made * source / capacity
        up = give * (blocks - x[core])
        rate[core] += up / capacity[core]
        side = half * (share @ blocks - edges)
        gas, _, feels = table(t)
        out = np.interp(edges if lumped else x[gap], feels, gas) * face
        if lumped:
            edge_rate = (side - out) / edge
        else:
            washed = film * beside * (edges - x[gap])
            rate[gap] += (washed - out) / capacity[gap]
            edge_rate = (side - washed) / edge
        taken, second_rate = 0.0, None
        if coolant:
            through = across * (x[tubes] - y[shell][::-1])
            rate[tubes] -= through / capacity[tubes]
            second_rate = coolant.transport(y, flows2)
            second_rate[shell] += through[::-1] / carries[shell]
            away = radiated(y[cold]) * (radiators + behind * opened(y[cold], flap)) / (cold.stop - cold.start)
            second_rate[cold] -= away / carries[cold]
            taken = away.sum()
        return (rate, (-up - share.T @ side) / block, edge_rate, second_rate), np.array([made, out.sum(), taken])

    t, sums, rows_out, peak = 0.0, np.zeros(3), [], 0.0
    flows = fuel.flows(flow)
    flows2 = coolant.flows(flow2) if coolant else None
    kept = lambda: float(capacity @ x + block * blocks.sum() + edge * edges.sum() + (carries @ y if coolant else 0.0))  # noqa: E731
    if lumped:
        kept = lambda: float(capacity[core] @ x[core] + block * blocks.sum() + edge * edges.sum())  # noqa: E731
    at_first, moved, stuck = kept(), -1e9, False
    while t < days * 86400:
        if not lumped and t - moved >= (0.0 if t < 1800 else 60.0) / finer:
            since = max(t - moved, 1.0) if moved >= 0 else 1.0
            flow = fuel.advance_flow(flow, x, rest, since)
            flows = fuel.flows(flow)
            if coolant:
                flow2 = coolant.advance_flow(flow2, y, rest2, since)
                flows2 = coolant.flows(flow2)
            moved = t
        if clogs and (stuck or x[gap].min() < salt.liquidus):
            stuck, flows = True, 0.0 * flows
        fastest = 0.0 if lumped else max(fuel.travel_rate(flows), coolant.travel_rate(flows2) if coolant else 0.0)
        h = min(longest / finer, 0.5 / finer / max(fastest, 1e-9), days * 86400 - t, max(t / 20, 0.5))
        first, one = change(t, x, blocks, edges, y, flows, flows2)
        ahead = [a if b is None else a + h * b for a, b in zip((x, blocks, edges, y), first, strict=True)]
        then, two = change(t + h, *ahead, flows, flows2)
        x, blocks, edges, y = (a if b is None else a + h * (b + c) / 2 for a, b, c in zip((x, blocks, edges, y), first, then, strict=True))
        t, sums = t + h, sums + h * (one + two) / 2
        _, inside, feels = table(t)
        wall = np.interp(edges if lumped else x[gap], feels, GRID if lumped else inside).max()
        rows_out.append((t, blocks.max(), x[core].max() if lumped else x.max(), x.min(), wall, y.max() if coolant else 0.0, y.min() if coolant else 0.0, flows[0], flows2[0] if coolant else 0.0, one[1], one[2], one[0]))
        peak = max(peak, blocks.max())
        if hurry and t > 86400 and blocks.max() < peak - 5:
            break
        if until_frozen and x.min() < salt.liquidus:
            break
    names = ("time", "graphite", "hottest", "coldest", "wall", "coolant_hottest", "coolant_coldest", "flow", "coolant_flow", "to_gas", "to_water", "made")
    found = dict(zip(names, np.array(rows_out).T, strict=True))
    place = int(found["graphite"].argmax())
    return found | {"peak": float(found["graphite"][place]), "peak_time": float(found["time"][place]), "wall_peak": float(found["wall"].max()),
                    "water": float(sums[2] / STEAM), "balance": float((sums[0] - sums[1] - sums[2] - kept() + at_first) / sums[0])}
