"""Two coolers, three, or water in place of outside air? Writes coolers.toml, in about ten seconds.

    PYTHONPATH=. python studies/minor_smr_integral/coolers.py

Seven days without power, and the drain tank, with all coolers and with one lost. In the `pool` cases
the outer side of the plates stands in water that boils at 373 K; the gas side is unchanged.
"""

import copy
import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import as_drawn

from minor.data.salt import SaltRangeWarning
from minor.design import integral
from minor.design.cooler import Cooler

HERE = Path(__file__).parent
BOILING = 373.15  # K
WATER = 2.257e6 + 4.19e3 * (BOILING - 308.0)  # J/kg, from warm water to steam
CASES = [(3, "air"), (2, "air"), (1, "air"), (2, "pool"), (1, "pool")]  # coolers that work


@dataclass(frozen=True)
class Pool(Cooler):
    """Plates in boiling water, whose film resists far less than that of the gas and is left out."""

    def cool(self, hot, flow):
        rate = flow * self.gas.heat_capacity
        film = 7.54 * self.gas.k((BOILING + hot) / 2) / (2 * self.gap)
        heat = (1 - math.exp(-film * self.area / rate)) * rate * (hot - BOILING)
        return {"heat": heat, "gas_outlet": hot - heat / rate, "air_outlet": BOILING, "air_flow": 0.0}


def work(case) -> dict:
    number, side = case
    warnings.simplefilter("ignore", SaltRangeWarning)
    choices = copy.deepcopy(as_drawn.load_choices())
    choices["air"]["stacks"] = number
    if side == "pool":
        built = integral.build_cooler
        integral.build_cooler = lambda c: Pool(**vars(built(c)))
    found = integral.work_out(choices)
    trace = found["loss"]["trace"]
    taken = sum((a[4] + b[4]) / 2 * (b[0] - a[0]) * 86400 for a, b in zip(trace[:-1], trace[1:], strict=True))
    checks = found["checks"]
    out = {"working": number, "side": side, "graphite_peak": found["loss"]["peak"], "graphite_limit": checks["graphite_without_power"][1],
           "tank_peak": found["drained"]["peak"], "tank_limit": checks["tank_temperature"][1],
           "gas_cold": found["air"]["inlet"], "gas_cold_limit": checks["concrete_warm"][1], "heat_in_operation": found["air"]["heat"]}
    return out | ({"water_for_7_days": taken / WATER} if side == "pool" else {})


def main():
    lines = ["# Written by coolers.py. K, W, kg. `working`: coolers left; the design has three."]
    with ProcessPoolExecutor(2) as pool:
        for row in pool.map(work, CASES):
            print(row, flush=True)
            lines += ["\n[[case]]", *(f'{k} = "{v}"' if isinstance(v, str) else f"{k} = {round(v, 1)}" for k, v in row.items())]
    (HERE / "coolers.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
