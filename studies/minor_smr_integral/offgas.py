"""Krypton, xenon and noble metals after they leave the fuel: heat, activity, beds, coils after a drain. Writes offgas.toml.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/offgas.py          two minutes; needs OpenMC for its decay chain

Path of the gas: pump bowls, empty drain tank, bed A (xenon 47 h), then a fifth of it bed B (xenon 90 days). Steady state
after a long run, fissions of uranium-235 or of plutonium-239. Targets R1 to R7: docs/design/design-review.md, ninth round.
"""

import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openmc.deplete
from as_drawn import build, load_choices
from openmc.deplete.cram import CRAM48
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import expm, spsolve

from minor.data.fission import ELECTRONVOLT
from minor.data.salt import load_salt
from minor.design import offgas
from minor.design.integral import (
    afterheat,
    build_cooler,
    drain_tubes,
    load_operation,
)
from minor.design.reference import load_circuit, load_design
from minor.design.smr import load_limits

HERE = Path(__file__).parent
FISSION_ENERGY, LONGEST = 200e6, 3e9  # eV; s, as in studies/fission_products
METALS = ("Nb", "Mo", "Tc", "Ru", "Rh", "Te")
METAL_TIME = 50.0  # s, noble metals leave the salt about as fast as the gas; longer gives less heat outside it
ON_GRAPHITE, ON_METAL, WITH_GAS = 0.1, 0.4, 0.5  # ORNL-4541, p. 38 (Briggs)
CURIE = 3.7e10
BED_A, BED_B = 47 * 3600.0, 90 * 86400.0  # s for xenon
SIDE = 0.2  # share of the flow that goes on to bed B
NORMAL_FLOW = 11 * 0.0283168 / 60 * 273.15 / 288.7 * 273 / 2250  # m^3/s at 273.15 K and 1 atm: 11 scfm of the MSBR, by power
PRESSURE = 101325 + 35e3  # in the tank, below the 50 kPa over the pump bowls
TANK_GAS = 900.0  # K, first guess that is checked against the result
BURNUP_TOOK = 50.0  # s, minor_smr_fuel.toml
DRAINED = 270.0  # s until the vessel is empty
STEEL_CAPACITY = 4.74e6  # J/(m^3 K), as in thermal/plant_1d.py
BED_TEMPERATURE, BED_COLD = 444.3, 313.15  # K, bed A as in the report, bed B in the hall
# Sv per Bq s/m^3 in a cloud without end, Federal Guidance Report 12, table III.1
CLOUD = {"Kr83_m1": 1.50e-18, "Kr85_m1": 7.48e-15, "Kr85": 1.19e-16, "Kr87": 4.12e-14, "Kr88": 1.02e-13, "Xe131_m1": 3.89e-16, "Xe133_m1": 1.37e-15,
         "Xe133": 1.56e-15, "Xe135_m1": 2.04e-14, "Xe135": 1.19e-14, "Xe138": 5.77e-14}
TIMES = (0, 60, 300, 600, 1800, 3600, 14400, 86400, 604800)  # s
THINNED = 1e-5  # s/m^3, mean of a year at 500 m, assumed


class Chain:
    """Decay of all fission products, and which leave the salt."""

    def __init__(self, fissile: str):
        chain = openmc.deplete.Chain.from_xml(os.environ["OPENMC_CHAIN_FILE"])
        self.active = [n for n in chain.nuclides if n.half_life and n.half_life < LONGEST and int(re.search(r"\d+", n.name)[0]) < 175]
        self.names = [n.name for n in self.active]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.element = np.array([re.match(r"[A-Z][a-z]?", n)[0] for n in self.names])
        self.rate = np.array([math.log(2) / n.half_life for n in self.active])
        self.energy = np.array([n.decay_energy for n in self.active]) * ELECTRONVOLT
        self.matrix = np.diag(-self.rate)
        for i, nuclide in enumerate(self.active):
            for mode in nuclide.decay_modes:
                if mode.type != "sf" and mode.target in self.index:
                    self.matrix[self.index[mode.target], i] += self.rate[i] * mode.branching_ratio
        yields = chain[fissile].yield_data
        yields = yields[min(yields.energies)]
        self.source = np.zeros(len(self.names))
        for name, value in zip(yields.products, yields.yields, strict=True):
            if name in self.index:
                self.source[self.index[name]] += value
        self.gas, self.metal = np.isin(self.element, ("Kr", "Xe")), np.isin(self.element, METALS)

    def steady(self, source, removal=0.0):
        return spsolve(csc_matrix(self.matrix - np.diag(np.broadcast_to(removal, self.rate.shape))), -source)

    def heat(self, atoms) -> float:
        return float(self.energy * self.rate @ atoms)

    def section(self, inflow, holdup: dict[str, float]):
        """Gas that flows through a volume: what leaves, and the atoms in it with all their daughters, which stay where they form."""
        left, inside = np.zeros_like(inflow), np.zeros_like(inflow)
        for element, time in holdup.items():
            which = np.flatnonzero(self.element == element)
            part = self.matrix[np.ix_(which, which)]
            left[which] = expm(csc_matrix(part * time)) @ inflow[which]
            inside[which] = np.linalg.solve(part, left[which] - inflow[which])
        born = self.matrix @ inside
        born[self.gas] = 0.0
        return left, inside + self.steady(born)


def path(fissile: str, power: float, gas_time: float, tank: float) -> dict:
    """W and Ci along the way of the gas; `tank` s in the empty drain tank."""
    c = Chain(fissile)
    source = c.source * power / FISSION_ENERGY / ELECTRONVOLT
    salt = c.steady(source, c.gas / gas_time + c.metal / METAL_TIME)
    metal = salt * c.metal / METAL_TIME
    stuck = c.steady(metal, c.gas / gas_time)  # iodine and other daughters stay where the metal is, their xenon does not
    returned = stuck * c.gas / gas_time
    first = salt * c.gas / gas_time + (ON_GRAPHITE + ON_METAL) * returned
    # each round a share of the gas gets through tank and bed A, and four fifths of that come back
    time = {e: tank + BED_A * (offgas.KRYPTON_SHARE if e == "Kr" else 1.0) for e in ("Kr", "Xe")}
    inflow = first.copy()
    for _ in range(200):
        after_tank, gas_tank = c.section(inflow, {"Kr": tank, "Xe": tank})
        after_tank = after_tank + WITH_GAS * returned
        after_a, in_a = c.section(after_tank, {e: t - tank for e, t in time.items()})
        new = first + (1 - SIDE) * after_a
        if np.abs(new - inflow).sum() < 1e-9 * new.sum():
            break
        inflow = new
    in_tank = gas_tank + WITH_GAS * stuck
    out, in_b = c.section(SIDE * after_a, {"Kr": BED_B * offgas.KRYPTON_SHARE, "Xe": BED_B})
    curies = {name: {k: float(v[c.index[name]] * c.rate[c.index[name]] / CURIE) for k, v in (("tank", gas_tank), ("bed_a", in_a), ("bed_b", in_b), ("a_day_out", out * 86400))}
              for name in CLOUD}
    later = {}  # the metals on surfaces after the reactor stops
    for seconds in TIMES:
        later[seconds] = c.heat(CRAM48(csc_matrix(c.matrix), stuck, seconds) if seconds else stuck)
    return {"total": c.heat(c.steady(source)), "salt": c.heat(salt), "tank": c.heat(in_tank), "tank_metal": WITH_GAS * c.heat(stuck), "bed_a": c.heat(in_a), "bed_a_first_hour": c.heat(c.section(after_tank, {"Kr": 3600 * offgas.KRYPTON_SHARE, "Xe": 3600.0})[1]),
            "bed_b": c.heat(in_b), "surfaces": (ON_GRAPHITE + ON_METAL) * c.heat(stuck),
            "curies": curies, "metals": later}


def tank_walls(heat: float, coolers: int) -> dict[str, float]:
    """K of the tubes of the empty drain tank that carry `heat` W to `coolers` coolers."""
    choices, size = load_choices(), build()["size"]
    choices["air"] = choices["air"] | {"stacks": coolers}
    draft = size["ground"] + size["cooler_height"] - (size["tank_top"] - size["tank_depth"] / 2)
    tubes = drain_tubes(choices, draft)
    shut, wide, leak = tubes.damper
    low, high = 400.0, 1300.0
    for _ in range(40):
        wall = (low + high) / 2
        opening = 1.0
        for _ in range(60):  # the damper follows the gas
            state = tubes.held(opening)._gas(wall)
            wanted = leak + (1 - leak) * min(max((state["outlet"] - shut) / (wide - shut), 0.0), 1.0)
            if abs(wanted - opening) < 1e-3:
                break
            opening += 0.3 * (wanted - opening)
        low, high = (wall, high) if state["heat"] < heat else (low, wall)
    return {"wall": wall, "opening": opening, "gas_flow": state["flow"], "gas_outlet": state["outlet"], "gas_inlet": state["inlet"], "watts": state["heat"]}


def main():
    limits, choices, built = load_limits(), load_choices(), build()
    power, size = limits["thermal_power"], built["size"]
    place = {"flow": built["flow"] / 2253, "volume": built["fuel_volume"]}
    turn = place["volume"] / place["flow"]
    out = {"bubbles": {}}
    for void in (0.002, 0.005, 0.01):
        for taken in (0.1, 0.2):  # share of the flow whose bubbles are taken out in one round
            # numbers of ORNL-4541, appendix A: bubbles of 0.020 in., 2 ft/h; solubility of xenon as in species/xenon_bubbles.py
            out["bubbles"][f"void_{void * 100:g}_side_{taken * 100:g}"] = offgas.bubble_time(void, 5.08e-4, 1.693e-4, 2.08e-4, turn / taken)
    volume = built["fuel_volume"] * (1 + choices["tank"]["spare"])
    hot = NORMAL_FLOW * TANK_GAS / 273.15 * 101325 / PRESSURE
    holdup = volume / hot
    out["flow"] = {"normal_litres_a_second": 1e3 * NORMAL_FLOW, "hot_litres_a_second": 1e3 * hot, "tank_volume": volume, "tank_hours": holdup / 3600,
                   "helium_kg_a_day_through_b": SIDE * NORMAL_FLOW * 0.17850 * 86400}
    slow = out["bubbles"]["void_0.5_side_20"]
    out["bubbles"]["burnup_took"] = BURNUP_TOOK
    with ProcessPoolExecutor(3) as pool:
        jobs = {(f, t): pool.submit(path, f, power, t, holdup) for f, t in (("U235", slow), ("Pu239", slow), ("U235", BURNUP_TOOK))}
        paths = {k: j.result() for k, j in jobs.items()}
    fast = paths["U235", BURNUP_TOOK]
    out["heat_U235_if_gas_left_in_50_s"] = {k: v for k, v in fast.items() if k not in ("curies", "metals")}
    for fissile in ("U235", "Pu239"):
        found = paths[fissile, slow]
        curies, metals = found.pop("curies"), found.pop("metals")
        out[f"heat_{fissile}"] = found
        out[f"metals_{fissile}"] = {f"after_{t}_s": v for t, v in metals.items()}
        for name, row in curies.items():
            out[f"curies_{fissile}.{name}"] = row
        out[f"release_{fissile}"] = {"dose_a_year": sum(CLOUD[n] * row["a_day_out"] * 365.25 * limits["capacity_factor"] * CURIE * THINNED for n, row in curies.items()),
                                     "krypton_85_a_year": curies["Kr85"]["a_day_out"] * 365.25 * limits["capacity_factor"]}
    worst = max(out[f"heat_{f}"]["tank"] for f in ("U235", "Pu239"))
    for coolers in (3, 2):
        out[f"tank_{coolers}_coolers"] = tank_walls(worst, coolers)
    # both streams of the closed circuit in the same coolers, mixed; rough, since each was worked out for its own
    tank, vessel = out["tank_3_coolers"], built["air"]
    flow = tank["gas_flow"] + vessel["flow"]
    mixed = (tank["gas_flow"] * tank["gas_outlet"] + vessel["flow"] * vessel["outlet"]) / flow
    for channels in (240, 300, 360, 420):
        for coolers in (3, 2):
            part = choices | {"cooler": choices["cooler"] | {"channels": channels}, "air": choices["air"] | {"stacks": coolers}}
            together = build_cooler(part).cool(mixed, flow)
            out[f"together_{channels}_channels_{coolers}_coolers"] = {"gas_in": mixed, "watts": together["heat"], "gas_outlet": together["gas_outlet"]}
    bed = max(out[f"heat_{f}"]["bed_a"] for f in ("U235", "Pu239"))
    mass_a = offgas.bed_mass(BED_A, NORMAL_FLOW, BED_TEMPERATURE, PRESSURE)
    first = max(out[f"heat_{f}"]["bed_a_first_hour"] for f in ("U235", "Pu239")) / (mass_a / 47)  # W/kg at the entrance
    out["bed_a"] = {"mass": mass_a, "watts": bed} | {f"entrance_rise_tube_{1e3 * d:g}_mm": offgas.centre_rise(first, 1.0, d) for d in (0.025, 0.05, 0.08)}
    out["bed_b"] = {"mass": offgas.bed_mass(BED_B, SIDE * NORMAL_FLOW, BED_COLD, PRESSURE), "watts": max(out[f"heat_{f}"]["bed_b"] for f in ("U235", "Pu239"))}
    coil, modules = built["coil"], int(choices["exchanger"]["modules"])
    inside, tall = coil.first / 2, size["coil_high"] - size["coil_low"]
    metal = max((out["metals_U235"], out["metals_Pu239"]), key=lambda m: m["after_3600_s"])
    known = [math.log(ON_METAL * metal[f"after_{t}_s"] / modules) for t in TIMES]
    heat = lambda t: math.exp(np.interp(math.log(t + DRAINED), np.log([max(x, 1) for x in TIMES]), known))  # noqa: E731
    steel = coil.tubes * coil.length * math.pi / 4 * (coil.outer**2 - (coil.outer - 2 * coil.wall) ** 2) * STEEL_CAPACITY
    between = math.pi / 4 * (coil.shell**2 - coil.first**2) * tall - coil.tubes * coil.length * math.pi / 4 * coil.outer**2
    second = load_salt("nabf4_naf_coolant")
    for name, more in (("dry", 0.0), ("full_of_coolant_that_stands", between * second.density(850) * second.heat_capacity(850))):
        out[f"coils_{name}"] = {"steel": steel, "extra": more} | offgas.radiating_bundle(heat, inside, coil.shell / 2, tall, coil.across, steel + more, 889.0, 900.0, 7 * 86400.0)
    loop = load_design()["coolant_loop"]
    held = load_circuit().loops * (math.pi / 4 * loop["pipe_diameter"] ** 2 * loop["pipe_length"] + loop["steam_generator_volume"]) + modules * between
    capacity = held * second.density(850) * second.heat_capacity(850)
    t, now = 0.0, 787.0
    while now < 1033 and t < 30 * 86400:
        now, t = now + 60 * modules * heat(t) / capacity, t + 60
    out["coolant_loop_alone"] = {"volume": held, "days_to_1033_K": t / 86400, "kelvin": now}
    out["check"] = {"decay_heat_of_the_plant_model": afterheat(0.0, power), "outlet_temperature": load_operation()["outlet_temperature"]}
    lines = ["# Written by offgas.py. W, Ci, s, K, kg, Sv; metals: heat of all noble metals that left the salt, by time after the reactor stops."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f'"{k}" = {v:.5g}' if "." in k else f"{k} = {v:.5g}" for k, v in row.items())]
    (HERE / "offgas.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
