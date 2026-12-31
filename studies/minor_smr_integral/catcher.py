"""Catcher for the tritium in the closed cooling gas. Writes catcher.toml. Seconds.

    PYTHONPATH=. uv run python studies/minor_smr_integral/catcher.py

Tritium into the gas: tritium.toml. Assumed values are the constants below. Targets N1 to N4: docs/design/design-review.md.
"""

import math
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np

from minor.design.catcher import GAS, GasLoop
from minor.design.cooler import NITROGEN
from minor.design.smr import load_limits
from minor.design.tritium import ATOMS_PER_CURIE, distribute, load_tritium

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from as_drawn import build, load_choices  # noqa: E402
from tritium import plant  # noqa: E402

VOLUME = 400.0  # m3, rough, docs/design/integral-vessel.md
HALL = 3600.0  # m3
LEAK = 0.01  # a day, assumed
HALF_LIFE = 12.32  # years, tritium
RENEWED = 1.0  # times a day, air of the hall, assumed
LIMIT = 20e-6  # Ci/m3, tritium as water, 10 CFR 835 appendix A
OXIDE_BED, RECOVERED = 723.0, 0.8  # K, share of heat got back; assumed
STREAMS = (0.05, 0.1, 0.2, 0.3, 0.45)
WATER = 0.018
SECOND = tuple(load_choices()["catcher"][k] for k in ("stream", "hydrogen"))  # chosen after the first choice had failed


def loop(made: float) -> GasLoop:
    built, choices = build(), load_choices()
    air = built["air"]
    hot, cold = (air["outlet"] + air["air_outlet"]) / 2, (air["inlet"] + choices["air"]["inlet"]) / 2
    return GasLoop(made, VOLUME, (air["outlet"] + air["inlet"]) / 2, built["cooler_area"], choices["cooler"]["plate"], hot, cold, 0.1, 0.99, LEAK)


def judged(gas: GasLoop) -> dict[str, float]:
    state, flow = gas.steady(), build()["air"]["flow"]
    side = NITROGEN.density(gas.cold) * gas.stream
    hall = state["leaks"] / HALL / RENEWED
    out = {"made": gas.made, "stream": gas.stream, "hydrogen_ppm": 1e6 * gas.hydrogen, "caught": state["caught"], "plates": state["plates"],
           "leaks": state["leaks"], "outside": state["plates"] + state["leaks"], "held": state["held"], "hall_over_limit": hall / LIMIT,
           "stream_share": side / flow, "day_without": gas.stopped()["released"],
           "heater_kW": side * NITROGEN.heat_capacity * (OXIDE_BED - gas.cold) * (1 - RECOVERED) / 1e3,
           "water_kg_a_year": gas.pressure * gas.stream / GAS / gas.cold * gas.hydrogen * WATER * 365.25 * 86400}
    return out | {"N1": out["outside"] <= 1, "N2": out["hall_over_limit"] <= 1, "N3": out["stream_share"] <= 0.05, "N4": out["day_without"] <= 10}


def study() -> dict[str, dict]:
    tritium = tomllib.loads((HERE / "tritium.toml").read_text(encoding="utf-8"))
    start = loop(tritium["start"]["design"]["fuel_walls"])
    # what the fuel salt holds, and could give to the tubes of the drain tank
    base = plant(tritium["production"]["year_0"])
    base["graphite"]["area"] = 0.0
    held = load_tritium()["compounds"]
    fuel = distribute(base, held["ratio"], held["removed"])
    inventory = 1e6 * build()["fuel_volume"] * (fuel["fuel_concentration"] + fuel["fluoride_concentration"]) / ATOMS_PER_CURIE
    found = {"fuel_salt": {"curies": inventory}, "plates": {"hot": start.hot, "cold": start.cold, "area": start.area, "conductance": start.conductance}, "first": judged(start)}
    for stream in STREAMS:
        for ppm in (0, 10, 100):
            found[f"stream_{1000 * stream:g}_hydrogen_{ppm}"] = judged(replace(start, stream=stream, hydrogen=ppm * 1e-6))
    second = replace(start, stream=SECOND[0], hydrogen=SECOND[1])
    found |= {"second": judged(second), "second_leak_five_times": judged(replace(second, leak=5 * LEAK)),
              "second_caught_90": judged(replace(second, caught=0.9)), "second_hydrogen_lost": judged(replace(second, hydrogen=0.0))}
    found["no_catcher"] = judged(replace(start, stream=0.0))
    found["leak_five_times"] = judged(replace(start, leak=5 * LEAK))
    found["caught_90"] = judged(replace(start, caught=0.9))
    for year in ("1", "5.5", "30"):
        found[f"first_in_year_{year.replace('.', '_')}"] = judged(replace(start, made=tritium_of(tritium, year)))
    found["sieve"] = sieve(tritium)
    return found


def sieve(tritium: dict) -> dict[str, float]:
    """Ci that the catcher takes up: nearly all that passes the vessel wall, for the share of the time that the plant runs, as in
    the burnup. Between two years of the burnup run the flow falls or grows by a constant share a year."""
    runs = load_limits()["capacity_factor"]
    held, years, walls = load_tritium()["compounds"], [], []
    for name, made in tritium["production"].items():
        base = plant(made)
        base["graphite"]["area"] = 0.0
        years.append(float(name.removeprefix("year_")))
        walls.append(distribute(base, held["ratio"], held["removed"])["fuel_walls"] / (ATOMS_PER_CURIE / 86400))
    at = np.linspace(0, 30, 30001)
    flow = 365.25 * runs * np.exp(np.interp(at, years, np.log(walls)))
    left = np.exp(-math.log(2) / HALF_LIFE * (30 - at))
    first = at <= 1
    return {"capacity_factor": runs, "first_year": float(np.trapezoid(flow[first], at[first])), "thirty_years": float(np.trapezoid(flow, at)),
            "left_after_thirty_years": float(np.trapezoid(flow * left, at)), "largest_flow_a_day": max(walls)}


def tritium_of(tritium: dict, year: str) -> float:
    for part in f"year_{year}".split("."):  # the name of the table has a dot in it
        tritium = tritium[part]
    return tritium["fuel_walls"]


def main():
    lines = ["# Written by catcher.py. Ci a day, m3/s, K; held: Ci in the gas; day_without: Ci out on a day with the catcher stopped; N1 to N4: met."]
    for name, row in study().items():
        lines += [f"\n[{name}]", *(f"{k} = {str(v).lower() if isinstance(v, bool) else f'{v:.4g}'}" for k, v in row.items() if not (isinstance(v, float) and math.isnan(v)))]
    (HERE / "catcher.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
