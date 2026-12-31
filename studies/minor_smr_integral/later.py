"""Decay heat of the burnt salt over ten years, the core without a drain, and a module that is taken out. Writes later.toml.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/later.py          two minutes; needs OpenMC for its decay chain

Targets Y1 to Y5: docs/design/design-review.md, fifteenth round.
"""

import math
import os
import pickle
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import openmc.data
import openmc.deplete
from openmc.deplete.cram import CRAM48
from scipy.sparse import csc_matrix, lil_matrix

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from above_core import photon_bins  # noqa: E402
from as_drawn import build, load_choices  # noqa: E402
from offgas import DRAINED, METAL_TIME, ON_METAL, STEEL_CAPACITY, Chain  # noqa: E402
from tank_dampers import INSULATION  # noqa: E402

from minor.data.fission import ELECTRONVOLT  # noqa: E402
from minor.data.salt import load_salt  # noqa: E402
from minor.design import offgas  # noqa: E402
from minor.design.drain import hold  # noqa: E402
from minor.design.integral import (  # noqa: E402
    GasCooling,
    _exponential_integral_2,
    afterheat,
    drain_tubes,
    load_operation,
    without_power,
)
from minor.design.smr import load_limits  # noqa: E402

BURNUP = "long_life_purge10_vessel2"
DAY, YEAR = 86400.0, 365.25 * 86400
TIMES = np.array([1, 10, 60, 600, 3600, 6 * 3600, DAY, 3 * DAY, 7 * DAY, 30 * DAY, 116 * DAY, 0.5 * YEAR, YEAR, 1.5 * YEAR, 2 * YEAR, 3 * YEAR, 5 * YEAR, 10 * YEAR])
KEEPS_WARM = 80e3  # W, tank_dampers.py
# 1/cm of iron over density, NIST XCOM, cm^2/g, by energy in MeV
IRON = ([0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 6.0], [0.372, 0.146, 0.110, 0.0841, 0.0670, 0.0599, 0.0488, 0.0426, 0.0362, 0.0306])


def salt_heat() -> np.ndarray:
    """W of all the salt of year 30 at TIMES, by nuclide decay; what has left with the gas is not in it."""
    chain = openmc.deplete.Chain.from_xml(os.environ["OPENMC_CHAIN_FILE"])
    states = pickle.loads((HERE.parent / "minor_smr_burnup" / "work" / f"{BURNUP}.pickle").read_bytes())[1]
    salt = next(s for s in states if s["year"] == 30)["salt"]
    index = {n.name: i for i, n in enumerate(chain.nuclides)}
    matrix, energy = lil_matrix((len(index), len(index))), np.zeros(len(index))
    for i, nuclide in enumerate(chain.nuclides):
        if nuclide.half_life:
            rate = math.log(2) / nuclide.half_life
            matrix[i, i] -= rate
            energy[i] = rate * nuclide.decay_energy * ELECTRONVOLT
            for mode in nuclide.decay_modes:
                if mode.target in index:
                    matrix[index[mode.target], i] += rate * mode.branching_ratio
                if "alpha" in mode.type:
                    matrix[index["He4"], i] += rate * mode.branching_ratio
    atoms = np.array([salt.get(n, 0.0) for n in index])
    sparse = csc_matrix(matrix)
    return np.array([energy @ CRAM48(sparse, atoms, t) for t in TIMES])


def between(times, values):
    return lambda t: float(np.exp(np.interp(math.log(max(t, 1.0)), np.log(times), np.log(values))))


def metals() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """By fissile nuclide: W of all metals that left the salt at TIMES, photons per s and bin after 30 days."""
    fissions, out = load_limits()["thermal_power"] / (200e6 * ELECTRONVOLT), {}
    slow = tomllib.loads((HERE / "offgas.toml").read_text(encoding="utf-8"))["bubbles"]["void_0.5_side_20"]
    for fissile in ("U235", "Pu239"):
        chain = Chain(fissile)
        salt = chain.steady(chain.source * fissions, chain.gas / slow + chain.metal / METAL_TIME)
        stuck = chain.steady(salt * chain.metal / METAL_TIME, chain.gas / slow)
        matrix = csc_matrix(chain.matrix)
        heat = np.array([chain.heat(CRAM48(matrix, stuck, t)) for t in TIMES])
        edges, number, energy = photon_bins(chain, CRAM48(matrix, stuck, 30 * DAY))
        out[fissile] = (heat, number, energy, edges)
    return out


def cask(number: np.ndarray, edges: np.ndarray, volume: float, dense: float, limit: float) -> float:
    """m of steel round a module, taken as a half space of source with `dense` g/cm^3, for `limit` Sv/h at the surface."""
    middle = (edges[1:] + edges[:-1]) / 2 / 1e6
    mass = np.exp(np.interp(np.log(middle), np.log(IRON[0]), np.log(IRON[1])))
    table = openmc.data.dose_coefficients("photon", "AP")
    factor = np.interp(middle * 1e6, *table) * 1e-12  # Sv cm^2

    def dose(wall):
        total = 0.0
        for n, m, f in zip(number, mass, factor, strict=True):
            paths = m * 7.85 * wall * 100
            total += n / volume * 1e-6 / 2 / (m * dense) * _exponential_integral_2(max(paths, 1.0)) * (1 + paths) * f * 3600
        return total

    low, high = 0.02, 1.0
    for _ in range(40):
        wall = (low + high) / 2
        low, high = (wall, high) if dose(wall) > limit else (low, wall)
    return high


def main():
    limits, built = load_limits(), build()
    size, coil = built["size"], built["coil"]
    salt, stuck = salt_heat(), metals()
    worst = max(stuck, key=lambda f: stuck[f][0][TIMES == DAY][0])
    heat = stuck[worst][0]
    out = {"heat_W": {f"after_{t:.6g}_s": v for t, v in zip(TIMES, salt, strict=True)}, "metals_W": {f"after_{t:.6g}_s": v for t, v in zip(TIMES, heat, strict=True)},
           "plant_model_W": {f"after_{t:.6g}_s": afterheat(t, limits["thermal_power"]) for t in TIMES if t <= 1e7}}
    tank = between(TIMES, salt)
    low, high = DAY, 10 * YEAR
    for _ in range(50):
        middle = math.sqrt(low * high)
        low, high = (middle, high) if tank(middle) > KEEPS_WARM else (low, middle)
    out["tank"] = {"years_to_80_kW": high / YEAR, "heat_after_10_years": salt[-1]}
    choices = load_choices()
    draft = size["ground"] + size["cooler_height"] - (size["tank_top"] - size["tank_depth"] / 2)
    tubes, radius = drain_tubes(choices, draft), size["tank_outer"]
    sides = INSULATION * 2 * math.pi * radius * (radius + size["tank_top"] - size["tank_bottom"])
    for name, leak in (("as_designed", None), ("tight", 0.005)):
        parts = [(1.0, tubes if leak is None else replace(tubes, damper=(*tubes.damper[:2], leak)))]
        found = hold(parts, load_salt("msre_fuel"), built["masses"]["salt"], load_operation()["outlet_temperature"], tank, choices["tank"]["start"], YEAR, sides)
        out[f"tank_{name}"] = {"peak": found["peak"], "first_crust_days": (found["crust"] or math.inf) / DAY, "all_frozen_days": (found["frozen"] or math.inf) / DAY,
                               "coldest_wall_in_a_year": found["coldest_wall"], "wall_at": next((row[0] / DAY for row in found["trace"] if row[2] < 473), math.inf)}
    together = between(TIMES, salt + 0.5 * heat)  # half of the metals went off with the gas
    for coolers in (3, 2, 1):
        choices = load_choices()
        choices["air"] = choices["air"] | {"stacks": coolers}
        air = GasCooling(choices, size, size["wall"], size["ground"])
        for name, source in (("plant_model", None), ("burnt_salt", together)):
            found = without_power(air, size, built["masses"], limits, heat_of=source)
            out[f"no_drain_{coolers}_coolers_{name}"] = {"graphite_peak": found["peak"], "days": found["peak_time"] / DAY, "wall_peak": found["wall_peak"], "end": found["end"]}
    modules, tall = size["modules"], size["coil_high"] - size["coil_low"]
    steel = coil.tubes * coil.length * math.pi / 4 * (coil.outer**2 - (coil.outer - 2 * coil.wall) ** 2)
    one = between(TIMES, ON_METAL * heat / modules)
    for wait in (7, 30, 90):
        found = offgas.radiating_bundle(lambda t, wait=wait: one(t + DRAINED + wait * DAY), coil.first / 2, coil.shell / 2, tall, coil.across, steel * STEEL_CAPACITY, 500.0, 330.0, 5 * DAY, step=2.0)
        out[f"module_after_{wait}_days"] = {"heat": one(wait * DAY), "hottest": found["peak"], "outer": found["outer_peak"]}
    room = math.pi / 4 * (coil.shell**2 - coil.first**2) * tall
    for fissile, (_, number, energy, edges) in stuck.items():
        wall = cask(number * ON_METAL / modules, edges, room, steel * 8.86 / room, 2e-3)
        inner, long = coil.shell / 2 + 0.05, tall + 1.5
        weight = 7850 * (math.pi * ((inner + wall) ** 2 - inner**2) * long + 2 * math.pi * (inner + wall) ** 2 * wall)
        out[f"cask_{fissile}"] = {"photon_watts": float(energy.sum()) * ON_METAL / modules * ELECTRONVOLT, "steel": wall, "tonnes": weight / 1e3, "module_tonnes": steel * 8860 / 1e3}
    lines = ["# Written by later.py. W, K, m, days or years as named."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f'"{k}" = {v:.5g}' for k, v in row.items())]
    (HERE / "later.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
