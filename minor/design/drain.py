"""Drain tank under the vessel: tubes closed at the bottom stand in the salt and gas cools them.

Gas falls through the inner tube, turns at the bottom and rises in the annulus along the hot wall,
then goes by itself to the coolers of the closed circuit and back. No water, no pump, no second salt. Units: m, kg, s, K, W.
"""

import math
from bisect import bisect_right
from dataclasses import dataclass, replace

from minor.design.circuit import GRAVITY
from minor.design.cooler import AIR, Cooler
from minor.thermal.friction import pipe as friction

STEFAN = 5.670e-8
PRANDTL = 0.7
LAMINAR = 4.9  # Nusselt number between two walls of which one is warm, rounded


@dataclass(frozen=True)
class Thimbles:
    count: int
    outer: float  # diameter of the outer tube
    wall: float
    inner: float  # outside diameter of the inner tube, thin and insulated
    length: float  # in the salt
    draft: float  # height of hot gas over the middle of the tank
    inlet: float  # K; with a cooler, that of the outside air
    loss: float  # velocity heads of inlet, turn and outlet
    emissivity: float
    conductivity: float
    cooler: Cooler | None = None  # without one, outside air flows through the tubes and leaves
    damper: tuple[float, float, float] | None = None  # K of the outgoing gas when shut and when open, share open when shut
    spread: float = 2.0  # radius of the salt that belongs to one tube, over that of the tube

    @property
    def area(self) -> float:
        return self.count * math.pi * self.outer * self.length

    @property
    def volume(self) -> float:
        return self.count * math.pi / 4 * self.outer**2 * self.length

    @property
    def reach(self) -> float:
        """Radius of the salt that belongs to one tube."""
        return self.outer / 2 * self.spread

    @property
    def flow_area(self) -> float:
        """Of the annuli of all tubes."""
        return self.count * math.pi / 4 * ((self.outer - 2 * self.wall) ** 2 - self.inner**2)

    def _salt_film(self, salt, hot: float, wall: float) -> float:
        """Natural convection on an upright wall, Churchill and Chu for every Rayleigh number. Frozen salt only conducts."""
        if hot <= salt.liquidus:
            # heat made evenly in a ring round each tube, from its mean temperature to the tube
            inside, outside = self.outer / 2, self.reach
            share = outside**2 / (outside**2 - inside**2)
            depth = share**2 * math.log(outside / inside) - share / 2 - 0.25
            return salt.conductivity(hot) / inside / depth
        middle = (hot + wall) / 2
        rho, mu, cp, k = (f(middle) for f in (salt.density, salt.viscosity, salt.heat_capacity, salt.conductivity))
        expansion = (salt.density(middle - 1) - salt.density(middle + 1)) / 2 / rho
        prandtl = mu * cp / k
        rayleigh = GRAVITY * expansion * max(hot - wall, 0.01) * self.length**3 * rho**2 / mu**2 * prandtl
        nusselt = (0.825 + 0.387 * rayleigh ** (1 / 6) / (1 + (0.492 / prandtl) ** (9 / 16)) ** (8 / 27)) ** 2
        return nusselt * k / self.length

    def _gas(self, wall: float, start: dict | None = None) -> dict[str, float]:
        """W and state of the gas of all tubes with the inside of the outer tube at `wall`; `start` is a state near it."""
        gas, inlet = self.cooler.gas if self.cooler else AIR, self.inlet
        bore = self.outer - 2 * self.wall
        gap = bore - self.inner  # hydraulic diameter of the annulus
        flow_area = math.pi / 4 * (bore**2 - self.inner**2)
        exchange = 1 / (1 / self.emissivity + self.inner / bore * (1 / self.emissivity - 1))
        hot_area, cold_area = math.pi * bore * self.length, math.pi * self.inner * self.length
        out, flow, cooled = (inlet + wall) / 2, 0.05, {}
        if start:
            inlet, out = start["inlet"], min(start["outlet"], wall)
        for _ in range(200):
            mean = (inlet + out) / 2
            drive = GRAVITY * self.draft * (gas.density(inlet) - gas.density(out))
            line = self.cooler.resistance(gas, mean) * self.count if self.cooler else 0.0
            for _ in range(15):
                reynolds = flow / flow_area * gap / gas.mu(mean)
                losses = self.loss + 2 * friction(reynolds) * self.length / gap
                square = losses / 2 / gas.density(mean) / flow_area**2
                flow = (-line + math.sqrt(line**2 + 4 * square * drive)) / 2 / square
            film = max(0.023 * reynolds**0.8 * PRANDTL**0.4, LAMINAR) * gas.k(mean) / gap
            low, high = mean, wall
            for _ in range(40):  # the inner tube gives the radiation it gets to the same gas
                tube = (low + high) / 2
                got = exchange * STEFAN * cold_area * (wall**4 - tube**4)
                low, high = (tube, high) if got > film * cold_area * (tube - mean) else (low, tube)
            heat = film * (hot_area * (wall - mean) + cold_area * (tube - mean))
            heat = min(heat, flow * gas.heat_capacity * (wall - inlet))  # slow gas leaves as hot as the wall, not hotter
            new = min(inlet + heat / flow / gas.heat_capacity, wall)
            back = inlet
            if self.cooler:
                cooled = self.cooler.cool(new, flow * self.count)
                back = cooled["gas_outlet"]
            if abs(new - out) + abs(back - inlet) < 2e-3:
                break
            out, inlet = (out + new) / 2, (inlet + back) / 2
        state = {"heat": heat * self.count, "flow": flow * self.count, "outlet": out, "inlet": inlet}
        return state | {k: v for k, v in cooled.items() if k.startswith("air")}

    def remove(self, salt, hot: float) -> dict[str, float]:
        """W and the state of wall and gas with the salt at `hot`."""
        if self.damper is None:
            return self._remove(salt, hot)
        shut, wide, leak = self.damper

        def surplus(opening):  # hotter gas opens, a wider opening makes the gas colder: one balance
            state = self.held(opening)._remove(salt, hot)
            return state, leak + (1 - leak) * min(max((state["outlet"] - shut) / (wide - shut), 0.0), 1.0) - opening

        low, high = leak, 1.0
        state, above = surplus(high)
        if above >= 0:
            return state | {"opening": high}
        state, below = surplus(low)
        if below <= 0:
            return state | {"opening": low}
        for _ in range(40):  # false position, with the end that stays halved
            opening = high - above * (high - low) / (above - below)
            state, left = surplus(opening)
            if abs(left) < 1e-3:
                break
            if left > 0:
                low, below, above = opening, left, above / 2
            else:
                high, above, below = opening, left, below / 2
        return state | {"opening": opening}

    def held(self, opening: float) -> "Thimbles":
        """The same tubes with their dampers fixed at `opening` of the full area."""
        return replace(self, damper=None, loss=self.loss / opening**2)

    def _remove(self, salt, hot: float) -> dict[str, float]:
        low, high, state = self.inlet + 20, hot, None
        bore = self.outer - 2 * self.wall
        steel = math.log(self.outer / bore) / (2 * math.pi * self.conductivity * self.length * self.count)
        for _ in range(40):
            wall = (low + high) / 2
            state = self._gas(wall, state)
            outside = wall + state["heat"] * steel
            given = self._salt_film(salt, hot, outside) * self.area * (hot - outside) if outside < hot else 0.0
            low, high = (wall, high) if given > state["heat"] else (low, wall)
        return state | {"wall": wall}


def cool_down(tubes: Thimbles, salt, mass: float, start: float, heat, begin: float, days: float = 7.0) -> dict:
    """All salt as one mass in the tank from `begin` s after shutdown; `heat(t)` in W. No heat to the
    steel of the tank or its surroundings is counted, and the latent heat on freezing is left out."""
    grid = [salt.liquidus + 10 * i for i in range(60)]
    table = [tubes.remove(salt, t)["heat"] for t in grid]

    def taken(t):
        i = min(max(int((t - grid[0]) / 10), 0), len(grid) - 2)
        return table[i] + (table[i + 1] - table[i]) * (t - grid[i]) / 10

    t, now, peak, frozen, trace, step = begin, start, (start, begin), None, [], 60.0
    while t < begin + days * 86400:
        if len(trace) < 1 or t - trace[-1][0] >= 1800:
            trace.append((t, now, heat(t), taken(now)))
        now += step * (heat(t) - taken(now)) / mass / salt.heat_capacity(now)
        t += step
        peak = max(peak, (now, t))
        if now <= salt.liquidus:
            frozen = t
            break
    return {"peak": peak[0], "peak_time": peak[1], "liquidus_time": frozen, "trace": trace}


def fluorine_stays(watts: float) -> float:
    """K above which frozen salt with `watts` per mole takes back all fluorine that its radiation sets free (ORNL-TM-3144, p. 23)."""
    return 9710.0 / math.log(1.15e9 / 0.17 / watts)


def hold(parts: list[tuple[float, Thimbles]], salt, mass: float, start: float, heat, begin: float, end: float, steel: float = 0.0,
         coldest: float = 420.0, hottest: float = 1200.0, spacing: float = 20.0) -> dict:
    """Salt as one mass from `begin` to `end` s after shutdown, through freezing and beyond.

    `parts`: share of the tubes and how these behave, for dampers that stick; each part is worked out as if all tubes were
    like it, so the coolers are shared only roughly. `steel`: W/K through the outside of the tank to its surroundings.
    """
    grid = [coldest + spacing * i for i in range(int((hottest - coldest) / spacing) + 1)]
    grid = sorted({*grid, salt.liquidus, salt.liquidus + 0.01})
    rows = []
    for t in grid:
        states = [(share, tubes.remove(salt, t)) for share, tubes in parts]
        rows.append((sum(share * s["heat"] for share, s in states) + steel * (t - parts[0][1].inlet), min(s["wall"] for _, s in states)))

    def at(t: float, column: int) -> float:
        i = min(max(bisect_right(grid, t) - 1, 0), len(grid) - 2)
        way = (t - grid[i]) / (grid[i + 1] - grid[i])
        return rows[i][column] * (1 - way) + rows[i + 1][column] * way

    t, now, molten, trace = begin, start, float(start > salt.liquidus), []
    peak, crust, freezes, frozen, wall = (start, begin), None, None, None, (math.inf, begin)
    while t < end:
        step = min(max(60.0, 1e-3 * t), end - t)
        gain = step * (heat(t) - at(now, 0)) / mass  # J/kg
        room = (salt.liquidus - now) * salt.heat_capacity(now)
        if molten == 1.0 and now + gain / salt.heat_capacity(now) > salt.liquidus or molten == 0.0 and gain < room:
            now += gain / salt.heat_capacity(now)
        else:  # the part of the heat that is left after the liquidus is reached melts or freezes
            left = gain - room
            now = salt.liquidus
            freezes = freezes or t
            molten += left / salt.fusion
            if molten <= 0:
                now, molten, frozen = now + molten * salt.fusion / salt.heat_capacity(now), 0.0, frozen or t
            elif molten >= 1:
                now, molten = now + (molten - 1) * salt.fusion / salt.heat_capacity(now), 1.0
        t += step
        peak, wall = max(peak, (now, t)), min(wall, (at(now, 1), t))
        crust = crust or (t if at(now, 1) < salt.liquidus else None)
        if not trace or t > 1.1 * trace[-1][0]:
            trace.append((t, now, at(now, 1), heat(t), molten))
    trace.append((t, now, at(now, 1), heat(t), molten))
    return {"peak": peak[0], "peak_time": peak[1], "crust": crust, "freezes": freezes, "frozen": frozen, "coldest_wall": wall[0], "coldest_time": wall[1],
            "trace": trace}


def drain_time(volume: float, high: float, low: float, pipe: float, length: float, loss: float,
               salt, temperature: float) -> float:
    """s to empty a vessel of even cross-section by one pipe; surface from `high` to `low` over its end."""
    mu, rho = salt.viscosity(temperature), salt.density(temperature)
    steps, total = 50, 0.0
    for i in range(steps):
        head = low + (high - low) * (1 - (i + 0.5) / steps)
        speed = 3.0
        for _ in range(20):
            speed = math.sqrt(2 * GRAVITY * head / (1 + loss + friction(rho * speed * pipe / mu) * length / pipe))
        total += volume / steps / speed / (math.pi / 4 * pipe**2)
    return total
