"""Where the tritium of a molten salt reactor goes, in steady state.

Equations of Briggs and Nestor, ORNL-TM-4804: hydrogen crosses a film of salt in proportion to the
difference of concentration, and a metal wall in proportion to the difference of the roots of the
pressure. Both salts are well mixed. Hydrogen and tritium behave alike; hydrogen comes from the
steam. Tritium fluoride forms in the fuel by UF4 + H2/2 = UF3 + HF and does not cross metal. Units of
the report: cm, s, atoms, atm, mm of metal.

Added here: tritium that the coolant salt holds in compounds, `ratio` times the elemental part, which
leaves with the coolant's purge (ORNL/TM-5759, section 8).
"""

import copy
import math
import tomllib
from importlib.resources import files

import numpy as np
from scipy.optimize import brentq

ATOMS_PER_CURIE = 3.7e10 * 12.32 * 365.25 * 86400 / math.log(2)
DAY = 86400.0


def load_tritium() -> dict:
    return tomllib.loads((files("minor.data") / "tritium.toml").read_text(encoding="utf-8"))


def at_temperature(rows: list[list[float]], temperature: float) -> float:
    """A coefficient that goes as exp(-a/T), fitted to all rows."""
    inverse, value = np.array(rows).T
    slope, start = np.polyfit(1 / inverse, np.log(value), 1)
    return float(math.exp(start + slope / temperature))


def _conductance(wall: dict) -> float:
    return wall["permeability"] * wall["area"] / wall["thickness"]


def lost(wall: dict, bulk: float, factor: float | None = None, area: float | None = None) -> float:
    """Atoms/s through a film to a wall with nothing behind it, or into graphite (`factor` per root of pressure)."""
    film = wall["film"] * (area or wall["area"])
    root = (factor if factor is not None else _conductance(wall)) * math.sqrt(wall["henry"])
    if bulk <= 0 or film == 0 or root == 0:
        return 0.0
    # film (bulk - s) = root sqrt(s)
    half = root / film / 2
    return root * bulk / (half + math.sqrt(half**2 + bulk))


def through(wall: dict, inside: float, outside: float) -> tuple[float, float, float]:
    """Atoms/s from `inside` to `outside` through film, metal and film, and the two concentrations at the metal."""
    first, last = wall["film"] * wall["area"], wall["film_out"] * wall["area"]
    metal = _conductance(wall)

    def surplus(flow):
        a, b = max(inside - flow / first, 0.0), max(outside + flow / last, 0.0)
        return metal * (math.sqrt(wall["henry"] * a) - math.sqrt(wall["henry_out"] * b)) - flow

    low, high = -last * outside, first * inside
    flow = brentq(surplus, low, high, xtol=1e-3, rtol=1e-13) if high > low else 0.0
    return flow, inside - flow / first, outside + flow / last


def upstream(wall: dict, flow: float, outside: float) -> tuple[float, float, float]:
    """Concentration in the fuel that drives `flow` into a coolant with `outside`, and those at the metal."""
    b = outside + flow / wall["film_out"] / wall["area"]
    root = flow / _conductance(wall) + math.sqrt(wall["henry_out"] * max(b, 0.0))
    a = max(root, 0.0) ** 2 / wall["henry"]
    return a + flow / wall["film"] / wall["area"], a, b


def _tagged(wall: dict, a: float, b: float) -> tuple[float, float]:
    """Tritium flow = first * (tritium inside) - second * (tritium outside), when hydrogen and tritium have a and b at the metal."""
    first, last, metal = wall["film"] * wall["area"], wall["film_out"] * wall["area"], _conductance(wall)
    up, down = (metal * math.sqrt(k / c) for k, c in ((wall["henry"], a), (wall["henry_out"], b)))
    share = 1 + up / first + down / last
    return up / share, down / share


def distribute(plant: dict, ratio: float = 0.0, removed: float = 0.0) -> dict[str, float]:
    """Flows of tritium in atoms/s, and concentrations in atoms/cm3.

    `ratio`: compounds over elemental tritium in the coolant; `removed`: their share that leaves its bypass stream.
    """
    graphite, purge, tubes = plant["graphite"], plant["purge"], plant["exchanger"]
    fuel_purge = purge["fuel_flow"] * purge["hydrogen"]
    coolant_purge = purge["coolant_flow"] * purge["coolant_hydrogen"]
    bound = purge["coolant_flow"] * removed * ratio
    fluoride_factor = plant["quotient"] * plant["fuel_ratio"] * math.sqrt(graphite["henry"]) / graphite["henry_fluoride"]

    def fuel_side(c: float) -> dict[str, float]:
        fluoride = fluoride_factor * math.sqrt(max(c, 0.0))
        sorbed = graphite["uptake"] * graphite["area"]
        return {
            "fuel_walls": sum(lost(w, c) for w in plant["fuel_walls"].values()),
            "graphite": lost(graphite, c, sorbed),
            "graphite_fluoride": lost(graphite | {"henry": graphite["henry_fluoride"]}, fluoride, sorbed),
            "fuel_purge": fuel_purge * max(c, 0.0),
            "fuel_purge_fluoride": purge["fuel_flow"] * purge["fluoride"] * fluoride,
        }

    def coolant_side(c: float) -> dict[str, float]:
        return {"coolant_walls": sum(lost(w, c) for w in plant["coolant_walls"].values()),
                "coolant_purge": coolant_purge * c, "compounds": bound * c,
                "steam": sum(through(w, c, w["hydrogen"])[0] for w in plant["steam_tubes"].values())}

    def surplus(logarithm: float) -> float:
        c = math.exp(logarithm)
        flow = sum(coolant_side(c).values())
        fuel = upstream(tubes, flow, c)[0]
        return sum(fuel_side(fuel).values()) + flow - plant["production"]

    coolant = math.exp(brentq(surplus, math.log(1e-6), math.log(1e18), xtol=1e-14, rtol=1e-14))
    flow = sum(coolant_side(coolant).values())
    fuel, a, b = upstream(tubes, flow, coolant)

    # tritium alone: every loss is proportional to its share, only the walls between two salts need more
    kept = sum(fuel_side(fuel).values()) / fuel
    into, back = _tagged(tubes, a, b)
    ends = coolant_side(coolant)
    steam = 0.0
    for wall in plant["steam_tubes"].values():
        steam += _tagged(wall, *through(wall, coolant, wall["hydrogen"])[1:])[0]  # tritium in the steam is taken as zero
    gone = (ends["coolant_walls"] + ends["coolant_purge"] + ends["compounds"]) / coolant + steam
    fuel_t, coolant_t = np.linalg.solve([[kept + into, -back], [-into, back + gone]], [plant["production"], 0.0])
    share_f, share_c = fuel_t / fuel, coolant_t / coolant
    found = {k: v * share_f for k, v in fuel_side(fuel).items()}
    found |= {k: v * share_c for k, v in ends.items() if k != "steam"} | {"steam": steam * coolant_t}
    return {k: float(v) for k, v in found.items()} | {
        "into_coolant": float(into * fuel_t - back * coolant_t), "fuel_concentration": float(fuel_t),
        "coolant_concentration": float(coolant_t), "fluoride_concentration": fluoride_factor * math.sqrt(fuel),
        "all_into_steam": ends["steam"], "all_into_coolant": flow, "all_fuel_concentration": fuel, "all_coolant_concentration": coolant,
    }


def adapted(data: dict, power: float, production: float, tube: dict, vessel: dict, bypass: float, temperatures: dict) -> dict:
    """The MSBR's coefficients for a plant of `power` MW that makes `production` atoms/s.

    `tube` and `vessel`: area cm2 and thickness mm; `bypass`: cm3/s of fuel salt through the gas contactor.
    The coolant side is not designed yet, so its areas and its flow are those of the MSBR by power.
    """
    plant, law = copy.deepcopy(data["msbr"]), data["against_temperature"]
    scale = power / plant["power"]
    plant["production"] = production
    plant["exchanger"] |= tube | {
        "permeability": at_temperature(law["permeability"], temperatures["tubes"]),
        "henry": at_temperature(law["henry_fuel"], temperatures["fuel"]),
        "henry_out": at_temperature(law["henry_coolant"], temperatures["coolant"])}
    film = plant["exchanger"]["film"]  # moving salt, unlike the MSBR's vessel
    plant["fuel_walls"] = {"vessel": vessel | {"film": film, "henry": at_temperature(law["henry_fuel"], temperatures["vessel"]),
                                                "permeability": at_temperature(law["permeability"], temperatures["vessel"])}}
    for part in ("coolant_walls", "steam_tubes"):
        for wall in plant[part].values():
            wall["area"] *= scale
    plant["purge"]["coolant_flow"] *= scale
    plant["purge"]["fuel_flow"] = bypass
    return plant
