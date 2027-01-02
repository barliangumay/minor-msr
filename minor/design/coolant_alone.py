"""Coolant loop that nobody drives: heat in the coils, a cooler that radiates to boiling water, and flow by weight. Units: m, kg, s, K, W, Pa."""

import numpy as np

from minor.components.network import Network

STEFAN = 5.670e-8
WATER = 373.15  # K, boiling at the pressure of the air
STEAM = 2.257e6  # J/kg
EMISSIVITY = 0.6  # of the pair: oxidised metal 0.7 against 0.8
STILL_GAS = 2.0  # W/(m^2 K), 20 mm of nitrogen that stands


def radiated(temperature):
    """W/m^2 from a salt pipe through a gap of gas to tubes with boiling water."""
    return EMISSIVITY * STEFAN * (temperature**4 - WATER**4) + STILL_GAS * (temperature - WATER)


def opened(temperature, flap: tuple[float, float, float]):
    """Share of a cooler that radiates behind a flap: K where it is shut, K where it is open, share that is left when it is shut."""
    shut, wide, leak = flap
    return leak + (1 - leak) * np.clip((temperature - shut) / (wide - shut), 0, 1)


def cool_down(loop: Network, heat, heated: str, cooled: str, area: float, start: float, end: float, longest: float = 20.0,
              behind: float = 0.0, flap: tuple[float, float, float] = (0.0, 1.0, 1.0)) -> dict[str, np.ndarray]:
    """`heat(t)` W goes evenly into the pipe `heated`; `area` m^2 of cooler lies along `cooled`, and `behind` m^2 more behind a flap. All salt is at `start` K and at rest.

    Second order in time for temperatures, flow implicit; pumps stand still. No latent heat: below the liquidus the numbers mean nothing.
    Rows of t, flow, hottest and coldest salt, salt that leaves the coils, heat taken so far.
    """
    hot, cold = loop.cells[heated], loop.cells[cooled]
    hot_count, cold_count = hot.stop - hot.start, cold.stop - cold.start
    capacity = loop.cell_mass * loop.salt.heat_capacity(start)
    x, flow, speeds = np.full(loop.size, float(start)), np.zeros(loop.basis.shape[1]), np.zeros(len(loop.pumps))
    t, taken, rows = 0.0, 0.0, []

    def change(y, now, flows):
        rate = loop.transport(y, flows)
        rate[hot] += heat(now) / hot_count / capacity[hot]
        away = radiated(y[cold]) * (area + behind * opened(y[cold], flap)) / cold_count
        rate[cold] -= away / capacity[cold]
        return rate, away.sum()

    while t < end:
        flows = loop.flows(flow)
        h = min(longest, 0.5 / max(loop.travel_rate(flows), 1e-9), end - t)
        flow = loop.advance_flow(flow, x, speeds, h)
        flows = loop.flows(flow)
        first, out1 = change(x, t, flows)
        second, out2 = change(x + h * first, t + h, flows)
        x = x + h * (first + second) / 2
        t, taken = t + h, taken + h * (out1 + out2) / 2
        rows.append((t, flows[0], x.max(), x.min(), x[hot].max(), taken))
    return dict(zip(("time", "flow", "hottest", "coldest", "coils", "taken"), np.array(rows).T, strict=True)) | {"stored": float(capacity @ (x - start))}
