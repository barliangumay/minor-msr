"""Tritium of the layout in one vessel on its way to the steam. Writes tritium.toml. Seconds.

    PYTHONPATH=. uv run python studies/minor_smr_integral/tritium.py [--burnup NAME]

Production: OpenMC for fresh salt (surroundings.toml), then with lithium-6 times flux of the burnup run. Coefficients of the
MSBR (minor/data/tritium.toml), with the tubes, the vessel and the flows of this layout. The steam generator and the coolant
pipes are not designed; theirs are those of the MSBR by power. Targets J1 to J5: docs/design/design-review.md.
"""

import argparse
import copy
import math
import sys
import tomllib
from pathlib import Path

import as_drawn

from minor.data.salt import load_salt
from minor.design import integral
from minor.design.reference import load_design
from minor.design.tritium import ATOMS_PER_CURIE, DAY, adapted, distribute, load_tritium

HERE = Path(__file__).parent
NOW = "long_life_purge5_vessel3"  # with the purer lithium, the groove and 5 % of the salt replaced a year
YEARS = (0, 1, 5.5, 16.5, 30)
CI = ATOMS_PER_CURIE / DAY  # atoms/s for 1 Ci a day
FLOWS = ("fuel_purge", "fuel_purge_fluoride", "graphite", "graphite_fluoride", "fuel_walls", "coolant_walls", "coolant_purge", "compounds", "steam")


def read(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def production(burnup: str, start: str | None = None) -> dict[float, float]:
    """Ci a day; `start` names the burnup whose fresh salt the OpenMC run had, if it is another one. Lithium-7 and fluorine give a few per cent; they are kept in proportion to lithium-6."""
    steps = read(HERE.parent / "minor_smr_burnup" / f"{burnup}.toml")["step"]
    fresh = read(HERE / "surroundings.toml")["outside"]["tritium_Ci_a_day"]
    fresh_salt = read(HERE.parent / "minor_smr_burnup" / f"{start}.toml")["step"][0] if start else steps[0]
    first = fresh_salt["li6"] * fresh_salt["flux"]
    flux = [s.get("flux", steps[-2]["flux"]) for s in steps]  # the last row has none
    return {s["year"]: fresh * s["li6"] * f / first for s, f in zip(steps, flux, strict=True)}


def plant(amount: float) -> dict:
    """`amount`: Ci a day."""
    limits, coolant, found = integral.load_operation(), load_design()["coolant"], as_drawn.build()
    size, coil = found["size"], found["coil"]
    cold, hot = limits["inlet_temperature"], limits["outlet_temperature"]
    fuel, other = (cold + hot) / 2, (coolant["cold_temperature"] + coolant["hot_temperature"]) / 2
    flow = found["flow"] / load_salt("msre_fuel").density(cold)
    height = size["surface"] + size["bottom"] * -1
    tube = {"area": 1e4 * size["modules"] * coil.area, "thickness": 1e3 * coil.wall}
    vessel = {"area": 1e4 * (2 * math.pi * size["inner"] * height + math.pi * size["inner"] ** 2), "thickness": 1e3 * size["wall"]}
    data = load_tritium()
    return adapted(data, limits["thermal_power"] / 1e6, amount * CI, tube, vessel, 0.1 * 1e6 * flow,
                   {"tubes": (fuel + other) / 2, "fuel": fuel, "coolant": other, "vessel": cold})


def changed(base: dict, part: str, **values) -> dict:
    new = copy.deepcopy(base)
    new[part] |= values
    return new


def cases(base: dict, held: dict, fuel_volume: float) -> dict[str, tuple[dict, float]]:
    """Plant and ratio of compounds, each with one difference from `design`. Graphite takes nothing up, unless named."""
    tube, ratio = base["exchanger"], held["ratio"]
    stronger = changed(base, "exchanger", film=3 * tube["film"], film_out=3 * tube["film_out"])
    reduced, oxidised = copy.deepcopy(base), copy.deepcopy(base)
    reduced["fuel_ratio"] = 20.0
    oxidised["fuel_ratio"] = 500.0
    bare = copy.deepcopy(base)
    for wall in bare["steam_tubes"].values():
        wall["permeability"] /= 100
    stripped = changed(base, "purge", fuel_flow=2 * 1e6 * fuel_volume / 50)
    purer = {"production": base["production"] / 5}  # lithium-6 a fifth of 0.005 %; what beryllium makes later is left out
    decided = changed(base, "purge", fuel_flow=2 * 1e6 * fuel_volume / 208) | purer  # gas out in 208 s, offgas.py; 31 December 2026
    return {
        "decided": (decided, ratio), "decided_ratio_400": (decided, ratio / 10), "decided_ratio_50": (decided, min(held["ratio_transient"])),
        "design": (base, ratio), "ratio_400": (base, ratio / 10), "ratio_50": (base, min(held["ratio_transient"])),
        "no_compounds": (base, 0.0), "no_compounds_oxide_on_steam_tubes": (bare, 0.0),
        "graphite_takes_up": (changed(base, "graphite", area=load_tritium()["msbr"]["graphite"]["area"] * graphite_share()), ratio),
        "gas_out_in_50_s": (stripped, ratio), "gas_out_in_50_s_ratio_400": (stripped, ratio / 10),
        "lithium_6_a_fifth_ratio_400": (base | purer, ratio / 10), "both_ratio_400": (stripped | purer, ratio / 10),
        "films_three_times": (stronger, ratio), "fuel_ratio_20": (reduced, ratio), "fuel_ratio_500": (oxidised, ratio),
        "coolant_bypass_half": (changed(base, "purge", coolant_flow=base["purge"]["coolant_flow"] / 2), ratio),
    }


def graphite_share() -> float:
    """Area of the salt channels over that of the MSBR's graphite."""
    core = load_design()["core"]
    pitch, radius = core["pitch"], core["diameter"] / 2
    channel = 2 * math.sqrt(math.pi * core["salt_fraction"]) * pitch  # wetted edge of a round channel in a cell, cm
    return channel * math.pi * radius**2 / pitch**2 * 2 * radius / load_tritium()["msbr"]["graphite"]["area"]


def study(burnup: str) -> dict[str, dict]:
    held, made = load_tritium()["compounds"], production(burnup)
    volume = as_drawn.build()["fuel_volume"]
    result = {"source": {"burnup": burnup}, "production": {f"year_{y:g}": v for y, v in made.items()}}
    def split(p, ratio):
        found = distribute(p, ratio, held["removed"])
        return {k: found[k] / CI for k in FLOWS}
    for year in YEARS:
        base = changed(plant(made[year]), "graphite", area=0.0)
        if year == 0:
            for name, (p, ratio) in cases(base, held, volume).items():
                result[f"start.{name}"] = split(p, ratio)
        else:
            result[f"year_{year:g}"] = split(base, held["ratio"])
            result[f"year_{year:g}.no_compounds"] = {"steam": split(base, 0.0)["steam"]}
    # first load and carrier salt with a fifth of the lithium-6, gas out in 208 s: the design since 31 December 2026
    purer = production(NOW, burnup)
    present, through = integral.build()["fuel_volume"], {}
    for year, amount in purer.items():
        base = changed(changed(plant(amount), "graphite", area=0.0), "purge", fuel_flow=2 * 1e6 * present / 208)
        now, weak = split(base, held["ratio"]), split(base, held["ratio"] / 10)
        through[year] = now["fuel_walls"]
        result[f"purer.year_{year:g}"] = {"production": amount, "fuel_walls": now["fuel_walls"], "steam": now["steam"], "steam_ratio_400": weak["steam"]}
    years = sorted(through)
    result["purer"] = {f"through_the_wall_in_{end}_years": sum(365.25 * (b - a) * (through[a] + through[b]) / 2 for a, b in zip(years, years[1:], strict=False) if b <= end) for end in (1, 30)}
    start = result["start.design"]["steam"]
    late = max(result[f"year_{y:g}"]["steam"] for y in YEARS if y >= 5.5)
    result["targets"] = {"J3": start <= 10, "J4": late <= 2, "J5": result["start.ratio_400"]["steam"] <= 10,
                         "steam_start": start, "steam_later": late, "steam_ratio_400": result["start.ratio_400"]["steam"]}
    return result


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--burnup", default="long_life_purge10_vessel2")
    found = study(options.parse_args().burnup)
    lines = ["# Written by tritium.py. Ci a day; J3 to J5: target met."]
    for name, row in found.items():
        lines.append(f"\n[{name}]")
        for k, v in row.items():
            lines.append(f'"{k}" = ' + (str(v).lower() if isinstance(v, bool) else f'"{v}"' if isinstance(v, str) else f"{v:.4g}"))
    (HERE / "tritium.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
