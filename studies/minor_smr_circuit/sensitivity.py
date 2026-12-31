"""What the first sizes of the primary circuit depend on. Writes sensitivity.toml.

    uv run python studies/minor_smr_circuit/sensitivity.py

`doubts` changes one input of the chosen circuit and keeps the tubes: how much more area the same
heat needs. `searched` changes one limit and searches again with two loops. `delayed` is the
reactivity lost by circulation, with the fractions of the MSRE. Takes about two minutes.
"""

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from run import LOOPS, RANGES, allowance, candidates, pick, table
from scipy.optimize import brentq

from minor.data.reactor import load_reactor
from minor.data.salt import load_salt
from minor.design import exchanger
from minor.design.circuit import fuel_flow, streams
from minor.design.exchanger import load_exchanger, required_area
from minor.design.reference import load_circuit, load_design
from minor.design.smr import load_limits
from minor.neutronics.point_kinetics import circulation_loss
from minor.thermal.heat_transfer import TURBULENT

HERE = Path(__file__).parent
# sizes of the changes: salt data as in paper 5, section 3.2, or the scatter between sources, assumed
DOUBTS = {
    "fuel_conductivity_25_percent_lower": ("fuel", "conductivity", 0.75),
    "fuel_viscosity_25_percent_higher": ("fuel", "viscosity", 1.25),
    "coolant_conductivity_25_percent_lower": ("coolant", "conductivity", 0.75),
    "coolant_viscosity_25_percent_higher": ("coolant", "viscosity", 1.25),
}
SHELL_MSRE = 1.854  # shell coefficient of the MSRE exchanger, calculated over reported
SEARCHES = {
    "as_chosen": {},
    "tube_length_limit_12_m": {"tube_length_limit": 12.0},
    "coolant_hot_minimum_none": {"coolant_hot_minimum": 0.0},
    "no_extra_area": {"area_allowance": 0.0},
    "pipe_speed_limit_4_m_per_s": {"pipe_speed_limit": 4.0},
    "coolant_drop_factor_1": {"coolant_drop_factor": 1.0},
}


class Changed:
    """A salt with one property multiplied by a factor."""

    def __init__(self, salt, name, factor):
        self._salt, self._name, self._factor = salt, name, factor

    def __getattr__(self, name):
        found = getattr(self._salt, name)
        return (lambda t: self._factor * found(t)) if name == self._name else found


def doubts(circuit, limits) -> dict:
    fuel, coolant = streams(circuit, limits)
    clean = required_area(circuit.exchanger, fuel, coolant)["area"]
    out = {}
    for name, (side, quantity, factor) in DOUBTS.items():
        a, b = fuel, coolant
        if side == "fuel":
            a = replace(fuel, salt=Changed(fuel.salt, quantity, factor))
        else:
            b = replace(coolant, salt=Changed(coolant.salt, quantity, factor))
        out[name] = 100 * (required_area(circuit.exchanger, a, b)["area"] / clean - 1)
    usual = exchanger.LEAKAGE_HEAT
    exchanger.LEAKAGE_HEAT = usual / SHELL_MSRE
    try:
        out["shell_coefficient_as_wrong_as_in_the_msre"] = 100 * (
            required_area(circuit.exchanger, fuel, coolant)["area"] / clean - 1)
    finally:
        exchanger.LEAKAGE_HEAT = usual
    out["all_five_root_sum_square"] = math.sqrt(sum(v**2 for v in out.values()))
    out["allowance_in_all"] = 100 * (allowance(limits) - 1)
    out["allowance_for_the_method"] = 100 * limits["area_allowance"]
    return out


def part_load(circuit, limits) -> dict:
    """Clean area needed over area built when both flows fall with the power and all four
    temperatures stay; and the coolant temperatures that carry half the power at full flow."""
    fuel, coolant = streams(circuit, limits)
    built = circuit.exchanger.area
    out = {}
    for share in (1.0, 0.75, 0.5, 0.25):
        less = [replace(s, mass_flow=share * s.mass_flow) for s in (fuel, coolant)]
        out[f"area_needed_over_built_{100 * share:.0f}"] = required_area(
            circuit.exchanger, *less)["area"] / built
    # half the heat at full flow: each salt changes by half as much; the clean area is the same
    clean = required_area(circuit.exchanger, fuel, coolant)["area"]
    middle, half = (fuel.inlet + fuel.outlet) / 2, (fuel.inlet - fuel.outlet) / 4
    rise = (coolant.outlet - coolant.inlet) / 2
    heat = -fuel.heat / 2

    def needed(cold):
        salts = replace(fuel, inlet=middle + half, outlet=middle - half), replace(
            coolant, inlet=cold, outlet=cold + rise)
        # heat capacities depend a little on temperature: the flows follow from the heat
        salts = [replace(s, mass_flow=s.mass_flow * heat / abs(s.heat)) for s in salts]
        return required_area(circuit.exchanger, *salts)["area"]

    cold = brentq(lambda t: needed(t) - clean, coolant.inlet,
                  min(middle - half, middle + half - rise) - 1)
    return out | {"half_power_full_flow_coolant_in": cold,
                  "half_power_full_flow_coolant_out": cold + rise}


def tube_reynolds(circuit, limits) -> tuple[float, float]:
    """At the hot and the cold end of the tubes."""
    fuel, hx = streams(circuit, limits)[0], circuit.exchanger
    return tuple(4 * fuel.mass_flow / (hx.tubes * math.pi * hx.inner * fuel.salt.viscosity(t))
                 for t in (fuel.inlet, fuel.outlet))


def turbulent(circuit, limits, core) -> dict:
    """Is the flow in the tubes turbulent everywhere, and what would that take?"""
    hot, cold = tube_reynolds(circuit, limits)
    rows = [r for r in candidates(limits, core, RANGES | {"loops": (LOOPS,)})
            if tube_reynolds(r["circuit"], limits)[1] >= TURBULENT]
    only_length = [r["circuit"].exchanger.length for r in rows if r["broken"] == ["tube_length_limit"]]
    hx, fuel, _, _ = load_exchanger("msdr")
    return {"hot": hot, "cold": cold, "msdr_cold": 4 * fuel.mass_flow / (
                hx.tubes * math.pi * hx.inner * fuel.salt.viscosity(fuel.outlet)),
            "turbulent_within_limits": sum(not r["broken"] for r in rows),
            "shortest_turbulent_tube": min(only_length)}


def resistances(circuit, limits) -> dict:
    found = required_area(circuit.exchanger, *streams(circuit, limits))
    hx = circuit.exchanger
    whole = 1 / found["overall"]
    fuel = hx.outer / hx.inner / found["tube_coefficient"] / whole
    coolant = 1 / found["shell_coefficient"] / whole
    return {"fuel": fuel, "coolant": coolant, "wall": 1 - fuel - coolant}


def search(changes: dict) -> dict:
    limits, core = load_limits() | changes, load_design()["core"]
    ranges = RANGES | {"loops": (LOOPS,)}
    if changes.get("coolant_hot_minimum") == 0:
        ranges = ranges | {"coolant_hot": (800.0, 820.0, 840.0, 866.5)}
    rows = candidates(limits, core, ranges)
    best = pick(rows)
    volume = best["balance"]["salt_volume"]
    return {"within_limits": sum(not r["broken"] for r in rows), "outside_core": volume["total"],
            "tubes_and_heads": volume["tubes"] + volume["exchanger_heads"], "pipes": volume["pipes"],
            "tube_length": best["circuit"].exchanger.length,
            "tubes": best["circuit"].exchanger.tubes,
            "pitch_ratio": best["choice"]["pitch_ratio"], "tube_speed": float(best["choice"]["tube_speed"]),
            "coolant_hot": best["choice"]["coolant_hot"], "pump_head": best["balance"]["pump_head"],
            "pipe_diameter": best["circuit"].pipe.diameter}


def delayed(limits, core, outside) -> dict:
    """Salt in the core against salt in loop and plenums, in time and in lost reactivity."""
    data, salt = load_reactor("msre"), load_salt("msre_fuel")
    size = core["diameter"] / 100
    flow = fuel_flow(limits) / salt.density(
        (limits["inlet_temperature"] + limits["outlet_temperature"]) / 2)
    inside = core["salt_fraction"] * math.pi / 4 * size**3
    plenums = limits["plenum_salt_depth"] * math.pi / 4 * size**2
    fractions, decay = (data[n].value for n in ("delayed_fractions", "decay_constants"))
    out = {"core_time": inside / flow, "total_fraction_pcm": 1e5 * sum(fractions)}
    for name, volume in outside.items():
        loop = (volume + plenums) / flow
        out |= {f"{name}_volume": volume, f"{name}_time_outside": loop, f"{name}_lost_pcm":
                1e5 * circulation_loss(fractions, decay, inside / flow, loop)}
    return out


def main():
    limits, design, circuit = load_limits(), load_design(), load_circuit()
    with ProcessPoolExecutor(3) as pool:
        flow = pool.submit(turbulent, circuit, limits, design["core"])
        found = dict(zip(SEARCHES, pool.map(search, SEARCHES.values()), strict=True))
    outside = {"scaled": limits["loop_volume_per_power"] * limits["thermal_power"],
               "sized": design["salt"]["outside_core"]}
    lines = ["# Written by sensitivity.py. SI units; doubts: per cent more area."]
    lines += table("doubts", doubts(circuit, limits))
    lines += table("tube_reynolds", flow.result())
    lines += table("part_load", part_load(circuit, limits))
    lines += table("resistance_share", resistances(circuit, limits))
    lines += table("delayed", delayed(limits, design["core"], outside))
    for name, values in found.items():
        lines += table(f"searched.{name}", values)
    (HERE / "sensitivity.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
